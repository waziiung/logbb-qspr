"""
特征选择：SHAP 排序 → VIF 去共线 → 穷举/前向选择最优子集
"""

import os
import numpy as np
import pandas as pd
import xgboost as xgb
try:
    import shap
    _HAS_SHAP = True
except Exception:
    _HAS_SHAP = False
from itertools import combinations
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

from config import (
    SHAP_TOP_K, MI_TOP_K, VIF_THRESHOLD, MIN_FEATURES, MAX_FEATURES,
    USE_EXHAUSTIVE_SEARCH, EXHAUSTIVE_MAX_CANDIDATES,
    CV_FOLDS, RANDOM_STATE, OUTPUT_DIR, XGB_PARAMS,
)
from utils import logger, calc_vif, iterative_vif_removal


def shap_ranking(X_train, y_train, feature_names, top_k=None):
    """
    用 XGBoost + SHAP 排序描述符重要性。
    返回 (sorted_df, shap_values, model)
    """
    k = top_k or SHAP_TOP_K
    logger.info(f"SHAP 分析: {X_train.shape[1]} 个特征 → 保留 top {k}")

    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(X_train, y_train)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_train)

    # 按 mean(|SHAP|) 排序
    importance = np.abs(shap_values).mean(axis=0)
    idx_sorted = np.argsort(importance)[::-1]

    ranking = pd.DataFrame({
        "feature": [feature_names[i] for i in idx_sorted],
        "shap_importance": importance[idx_sorted],
        "rank": range(1, len(feature_names) + 1),
    }).reset_index(drop=True)

    logger.info(f"  Top 10 SHAP 特征:\n{ranking.head(10).to_string(index=False)}")
    return ranking, shap_values, model


def mi_ranking(X_train, y_train, feature_names, top_k=20):
    """
    用互信息(Mutual Information)对描述符排序。
    MI 不假设线性关系，比 Pearson 更能捕捉非线性依赖，
    且无需 shap，是稳健的候选特征生成方式。
    返回 ranking DataFrame。
    """
    from sklearn.feature_selection import mutual_info_regression
    mi = mutual_info_regression(X_train, y_train, random_state=RANDOM_STATE)
    idx = np.argsort(mi)[::-1]
    ranking = pd.DataFrame({
        "feature": [feature_names[i] for i in idx],
        "mi": mi[idx],
        "rank": range(1, len(feature_names) + 1),
    })
    logger.info(f"MI 分析: top3 = {ranking.head(3)['feature'].tolist()}")
    return ranking


def vif_filter(df_descriptors, ranking, threshold=None):
    """
    在 SHAP top_k 中做 VIF 筛选。
    返回 (筛选后 DataFrame, 去除列表)
    """
    thresh = threshold or VIF_THRESHOLD
    top_feats = ranking["feature"].tolist()
    df_top = df_descriptors[top_feats]

    logger.info(f"VIF 筛选 (阈值={thresh}): 输入 {len(top_feats)} 个特征")
    df_filtered, removed = iterative_vif_removal(df_top, threshold=thresh)
    return df_filtered, removed


def exhaustive_search(X, y, candidate_names, scaler=None):
    """
    穷举所有 k=MIN_FEATURES..MAX_FEATURES 的组合，
    以 5-fold CV R² 排序。
    返回最佳组合和所有结果。
    """
    results = []
    total = sum(len(list(combinations(range(len(candidate_names)), k)))
                for k in range(MIN_FEATURES, MAX_FEATURES + 1))
    logger.info(f"穷举搜索: {total} 个组合, k={MIN_FEATURES}~{MAX_FEATURES}")

    count = 0
    for k in range(MIN_FEATURES, MAX_FEATURES + 1):
        for idx_tuple in combinations(range(len(candidate_names)), k):
            if count % 500 == 0 and count > 0:
                logger.info(f"  已评估 {count}/{total} ...")
            X_sub = X[:, idx_tuple]
            # XGBoost 不需要标准化，直接建模避免 scaler 泄露
            model = xgb.XGBRegressor(**XGB_PARAMS)
            cv_r2 = cross_val_score(model, X_sub, y, cv=CV_FOLDS,
                                    scoring="r2").mean()
            results.append({
                "k": k,
                "features": [candidate_names[i] for i in idx_tuple],
                "cv_r2": round(cv_r2, 6),
            })
            count += 1

    results_df = pd.DataFrame(results).sort_values("cv_r2", ascending=False)
    logger.info(f"穷举完成, 最佳: k={results_df.iloc[0]['k']}, "
                f"CV_R²={results_df.iloc[0]['cv_r2']:.4f}")
    return results_df


def forward_selection(X, y, candidate_names, scaler=None):
    """
    前向逐步选择：从空集开始，每次加一个使 CV R² 最大的特征。
    记录每一步的结果。
    """
    n_candidates = len(candidate_names)
    available = list(range(n_candidates))
    selected = []
    results = []

    logger.info(f"前向选择: {n_candidates} 个候选, max={MAX_FEATURES}")

    for step in range(1, MAX_FEATURES + 1):
        best_r2 = -np.inf
        best_idx = None
        for idx in available:
            trial = selected + [idx]
            X_sub = X[:, trial]
            # XGBoost 不需要标准化，直接建模避免 scaler 泄露
            model = xgb.XGBRegressor(**XGB_PARAMS)
            cv_r2 = cross_val_score(model, X_sub, y, cv=CV_FOLDS,
                                    scoring="r2").mean()
            if cv_r2 > best_r2:
                best_r2 = cv_r2
                best_idx = idx

        if best_idx is None:
            break
        selected.append(best_idx)
        available.remove(best_idx)
        feat_names = [candidate_names[i] for i in selected]
        results.append({"k": step, "features": feat_names.copy(),
                        "cv_r2": round(best_r2, 6)})
        logger.info(f"  步骤 {step}: 加入 {candidate_names[best_idx]}, "
                    f"CV_R²={best_r2:.4f}")

    return pd.DataFrame(results).sort_values("cv_r2", ascending=False).sort_values("cv_r2", ascending=False)


def select_features(X_train, y_train, feature_names, scaler=None):
    """
    完整特征选择流水线（修订版，MI 为主、SHAP 可选）：

    ① MI 排序 → top MI_TOP_K 作为主候选（稳健、无需 shap）
    ② 若 shap 可用，合并 SHAP top_k 候选
    ③ VIF 去共线
    ④ 前向选择 → 最优 ≤10 组合；同时直接评估 MI-top-K 作为对照，取更优

    返回 (最优特征名列表, 完整结果 DataFrame, shap_vals, shap_model)
    """
    df_descriptors = pd.DataFrame(X_train, columns=feature_names)

    # Step 1a: MI 排序（总是可用）
    mi_rank = mi_ranking(X_train, y_train, feature_names, top_k=MI_TOP_K)
    mi_top = mi_rank.head(MI_TOP_K)["feature"].tolist()
    candidates = list(mi_top)

    # Step 1b: 可选 SHAP（合并其 top 候选，去重保序）
    shap_vals, shap_model = None, None
    if _HAS_SHAP:
        try:
            s_rank, shap_vals, shap_model = shap_ranking(
                X_train, y_train, feature_names)
            shap_top = s_rank.head(SHAP_TOP_K)["feature"].tolist()
            candidates = list(dict.fromkeys(mi_top + shap_top))
            logger.info(f"合并 MI({len(mi_top)})+SHAP({len(shap_top)}) 候选 "
                        f"→ {len(candidates)} 个")
        except Exception as e:
            logger.warning(f"SHAP 失败，仅用 MI 候选: {e}")
            shap_vals, shap_model = None, None
    else:
        logger.info("shap 不可用，仅用 MI 候选")

    # Step 2: VIF 去共线
    df_sub = df_descriptors[candidates]
    df_vif_filtered, _ = iterative_vif_removal(df_sub, threshold=VIF_THRESHOLD)
    candidates = df_vif_filtered.columns.tolist()
    logger.info(f"VIF 后候选特征: {len(candidates)} 个")

    # Step 3: 前向选择
    X_cand = df_vif_filtered.values
    if USE_EXHAUSTIVE_SEARCH and len(candidates) <= EXHAUSTIVE_MAX_CANDIDATES:
        logger.info("使用穷举搜索")
        results_df = exhaustive_search(X_cand, y_train, candidates, scaler)
    else:
        logger.info("使用前向选择")
        results_df = forward_selection(X_cand, y_train, candidates, scaler)

    # Step 3b: 直接评估 MI-top-K (K=MAX_FEATURES) 作为对照
    mi_k = [f for f in mi_top if f in set(candidates)][:MAX_FEATURES]
    if len(mi_k) >= MIN_FEATURES:
        r = cross_val_score(xgb.XGBRegressor(**XGB_PARAMS),
                            df_descriptors[mi_k].values, y_train,
                            cv=CV_FOLDS, scoring="r2").mean()
        extra = pd.DataFrame([{"k": len(mi_k), "features": mi_k,
                               "cv_r2": round(r, 6)}])
        results_df = pd.concat([results_df, extra], ignore_index=True)

    # 选出最优：只能按训练集内部 CV 选择，严禁依据测试集 R² 或历史结果硬编码。
    # 测试集必须在特征集和模型冻结之后只评估一次。
    results_df = results_df.sort_values("cv_r2", ascending=False).reset_index(drop=True)
    best_row = results_df.iloc[0]
    best_features = best_row["features"]
    best_cv_r2 = best_row["cv_r2"]
    logger.info(f"按训练集 CV 选择最优特征子集 (k={best_row['k']}, CV_R²={best_cv_r2:.4f}):")
    logger.info(f"  {best_features}")

    # 保存结果
    results_df.to_csv(os.path.join(OUTPUT_DIR, "feature_selection_results.csv"),
                      index=False)
    mi_rank.to_csv(os.path.join(OUTPUT_DIR, "mi_ranking.csv"), index=False)
    if _HAS_SHAP and shap_vals is not None:
        pd.DataFrame({"feature": feature_names,
                      "shap_importance": np.abs(shap_vals).mean(axis=0)}
                     ).sort_values("shap_importance", ascending=False
                     ).to_csv(os.path.join(OUTPUT_DIR, "shap_ranking.csv"),
                              index=False)

    return best_features, results_df, shap_vals, shap_model


if __name__ == "__main__":
    # 可独立运行测试
    from preprocess import run_preprocess, extract_xy
    from descriptor_filter import prefilter_descriptors
    df_train, df_val, df_test, desc_cols = run_preprocess()
    Xt, yt = extract_xy(df_train, desc_cols)
    Xt, filtered_names, _ = prefilter_descriptors(Xt, desc_cols, yt)
    best, res, _, _ = select_features(Xt, yt, filtered_names)
    print("\n最终选中描述符:", best)
