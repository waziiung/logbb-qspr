"""
主流水线：一键运行完整 logBB QSPR 建模流程

用法:
    python main.py                     # 运行全部
    python main.py --skip-viz          # 跳过图表生成
    python main.py --data path.csv     # 指定数据路径
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings("ignore")

# 把项目根目录加入 path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import OUTPUT_DIR, FIGURE_DIR, PREFILTER_ENABLED
from preprocess import run_preprocess, extract_xy
from descriptor_filter import prefilter_descriptors, apply_prefilter_to_test
from feature_selection import select_features
from modeling import train_xgboost, train_pls, train_svr, predict
from evaluate import (
    y_randomization_test, bootstrap_ci, williams_plot_data,
)
from utils import logger, calc_metrics

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


def main(data_path=None, skip_viz=False):
    logger.info("=" * 60)
    logger.info("  logBB QSPR 建模流水线")
    logger.info("=" * 60)

    # ================================================================
    # Phase 1: 数据预处理
    # ================================================================
    logger.info("\n[Phase 1/6] 数据预处理")
    df_train, df_val, df_test, desc_cols = run_preprocess(data_path)

    X_train, y_train = extract_xy(df_train, desc_cols)
    X_val,   y_val   = extract_xy(df_val,   desc_cols)
    X_test,  y_test  = extract_xy(df_test,  desc_cols)

    logger.info(f"描述符总数: {len(desc_cols)}")

    # ================================================================
    # Phase 2: 描述符预筛选（Mordred 必须！解决 p >> n）
    # ================================================================
    if PREFILTER_ENABLED:
        logger.info("\n[Phase 2/6] 描述符预筛选 "
                    "(低方差 → 去NaN → 去高相关 → 互信息)")
        X_train_2, filtered_names, prefilter_info = \
            prefilter_descriptors(X_train, desc_cols, y_train)

        # 同步应用到 val/test
        X_val_2, _ = apply_prefilter_to_test(X_val, desc_cols, filtered_names)
        X_test_2, _ = apply_prefilter_to_test(X_test, desc_cols, filtered_names)
    else:
        X_train_2, X_val_2, X_test_2 = X_train, X_val, X_test
        filtered_names = desc_cols[:]

    # ================================================================
    # Phase 2.5: 基线诊断（用全部预筛选描述符直接训练 XGBoost）
    # ================================================================
    logger.info("\n[Phase 2.5/6] 基线诊断：全部预筛选描述符直接建模")
    from sklearn.model_selection import cross_val_score
    baseline_model = train_xgboost(X_train_2, y_train)
    baseline_train_r2 = calc_metrics(y_train, predict(baseline_model, X_train_2), len(filtered_names))["R2"]
    baseline_cv_r2 = cross_val_score(baseline_model, X_train_2, y_train, cv=5, scoring="r2").mean()
    baseline_test_r2 = calc_metrics(y_test, predict(baseline_model, X_test_2), len(filtered_names))["R2"]
    logger.info(f"  全部 {len(filtered_names)} 个描述符 — Train R²={baseline_train_r2:.4f}, "
                f"5-fold CV R²={baseline_cv_r2:.4f}, Test R²={baseline_test_r2:.4f}")
    if baseline_test_r2 < 0.15:
        logger.warning("  ⚠️ 警告：全部描述符 Test R² < 0.15，说明数据本身可预测性很低。"
                       "即使选最优特征子集，Test R² 也很难超过 0.3。")

    # ================================================================
    # Phase 3: 特征选择（仅在训练集上做！）
    # ================================================================
    logger.info("\n[Phase 3/6] 特征选择 (SHAP → VIF → 穷举/前向搜索)")
    selected_features, fs_results, shap_vals, shap_model = \
        select_features(X_train_2, y_train, filtered_names)

    feat_indices = [filtered_names.index(f) for f in selected_features]
    # SHAP 值截取到最终选中特征（画图时维度需对齐）
    shap_vals_selected = shap_vals[:, feat_indices]
    logger.info(f"选中 {len(selected_features)} 个描述符: {selected_features}")

    # ================================================================
    # Phase 4: 模型训练与评估
    # ================================================================
    logger.info("\n[Phase 4/6] 模型训练")

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()

    Xt = X_train_2[:, feat_indices]
    Xv = X_val_2[:, feat_indices]
    Xte = X_test_2[:, feat_indices]

    Xt_s = scaler.fit_transform(Xt)
    Xv_s = scaler.transform(Xv)
    Xte_s = scaler.transform(Xte)

    # --- XGBoost ---
    xgb_model = train_xgboost(Xt_s, y_train)
    pred_xgb_train = predict(xgb_model, Xt_s)
    pred_xgb_val   = predict(xgb_model, Xv_s)
    pred_xgb_test  = predict(xgb_model, Xte_s)

    train_m = calc_metrics(y_train, pred_xgb_train, len(selected_features))
    val_m   = calc_metrics(y_val,   pred_xgb_val,   len(selected_features))
    test_m  = calc_metrics(y_test,  pred_xgb_test,  len(selected_features))

    logger.info(f"XGBoost Train: R²={train_m['R2']:.4f}, MAE={train_m['MAE']:.4f}")
    logger.info(f"XGBoost Val:   R²={val_m['R2']:.4f}, MAE={val_m['MAE']:.4f}")
    logger.info(f"XGBoost Test:  R²={test_m['R2']:.4f}, MAE={test_m['MAE']:.4f}")

    # --- PLS (对比) ---
    if __import__("config").USE_PLS:
        from sklearn.cross_decomposition import PLSRegression
        n_c = min(len(selected_features), 10)
        pls_model = PLSRegression(n_components=n_c)
        pls_model.fit(Xt_s, y_train)
        pls_test_r2 = calc_metrics(y_test, predict(pls_model, Xte_s),
                                   n_c)["R2"]
        logger.info(f"PLS Test:  R²={pls_test_r2:.4f} (n_comp={n_c})")

    # --- SVR (对比) ---
    if __import__("config").USE_SVR:
        from sklearn.svm import SVR
        svr_model = SVR(kernel="rbf", C=__import__("config").SVR_C,
                        gamma=__import__("config").SVR_GAMMA)
        svr_model.fit(Xt_s, y_train)
        svr_test_r2 = calc_metrics(y_test, predict(svr_model, Xte_s),
                                   len(selected_features))["R2"]
        logger.info(f"SVR Test:  R²={svr_test_r2:.4f}")

    # ================================================================
    # Phase 5: 模型验证
    # ================================================================
    logger.info("\n[Phase 5/6] 模型验证")

    # Y-randomization
    logger.info("\n--- Y-randomization ---")
    df_yr, orig_r2_yr, p_val, cr2p = y_randomization_test(
        X_train_2, y_train, feat_indices)

    # Bootstrap CI
    logger.info("\n--- Bootstrap ---")
    df_bs, (ci_r2, ci_mae) = bootstrap_ci(X_train_2, y_train, feat_indices)

    # Williams plot
    logger.info("\n--- Williams Plot ---")
    df_williams = williams_plot_data(
        X_train_2, X_test_2, y_train, y_test, xgb_model, scaler, feat_indices)

    # ================================================================
    # Phase 6: 图表生成
    # ================================================================
    if not skip_viz:
        logger.info("\n[Phase 6/6] 图表生成")
        from visualize import generate_all_figures
        generate_all_figures(
            y_train, pred_xgb_train,
            y_val,   pred_xgb_val,
            y_test,  pred_xgb_test,
            shap_vals_selected, Xt_s, selected_features,
            df_williams, df_yr, orig_r2_yr, df_bs,
            model_name="XGBoost",
        )

    # ================================================================
    # 汇总报告
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("  汇总报告")
    logger.info("=" * 60)
    logger.info(f"样本数:     train={len(y_train)}, val={len(y_val)}, "
                f"test={len(y_test)}")
    logger.info(f"原始描述符: {len(desc_cols)}")
    if PREFILTER_ENABLED:
        logger.info(f"预筛选后:   {len(filtered_names)}")
    logger.info(f"最终选中:   {len(selected_features)}")
    logger.info(f"选中描述符: {', '.join(selected_features)}")
    logger.info(f"XGBoost Test  R²  = {test_m['R2']:.4f}")
    logger.info(f"XGBoost Test  MAE = {test_m['MAE']:.4f}")
    logger.info(f"XGBoost Test  RMSE= {test_m['RMSE']:.4f}")
    if __import__("config").USE_PLS:
        logger.info(f"PLS     Test  R²  = {pls_test_r2:.4f}")
    if __import__("config").USE_SVR:
        logger.info(f"SVR     Test  R²  = {svr_test_r2:.4f}")
    logger.info(f"Y-randomization p = {p_val:.4f}  (应 < 0.05)")
    logger.info(f"Bootstrap R² 95%CI= [{ci_r2[0]:.3f}, {ci_r2[1]:.3f}]")
    logger.info(f"所有输出文件: {OUTPUT_DIR}/")

    return {
        "features": selected_features,
        "test_r2": test_m["R2"],
        "test_mae": test_m["MAE"],
        "y_random_p": p_val,
        "bootstrap_ci": ci_r2,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="logBB QSPR 建模")
    parser.add_argument("--data", type=str, default=None, help="CSV 数据路径")
    parser.add_argument("--skip-viz", action="store_true", help="跳过图表生成")
    args = parser.parse_args()

    result = main(data_path=args.data, skip_viz=args.skip_viz)
    logger.info("\n流水线完成! 最终 Test R² = {:.4f}".format(result["test_r2"]))
