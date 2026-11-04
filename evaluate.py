"""
模型验证：Y-randomization、Bootstrap CI、适用域 (Williams plot)
"""

import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from scipy import stats

from config import (
    N_Y_RANDOM, N_BOOTSTRAP, LEVERAGE_THRESHOLD,
    XGB_PARAMS, RANDOM_STATE, OUTPUT_DIR,
)
from utils import logger, calc_metrics
from modeling import predict


# ============================================================
# Y-randomization（y 值随机打乱，检测偶然高 R²）
# ============================================================
def y_randomization_test(X, y, feature_indices=None, n_iter=None):
    """
    打乱 y 值 N 次，每次重新训练 XGBoost，记录 R²。
    若原始 R² 显著高于打乱分布的 R²，说明模型不是偶然的。

    返回 DataFrame: 每次打乱的 R²
    """
    n = n_iter or N_Y_RANDOM
    if feature_indices is not None:
        X = X[:, feature_indices]

    # 先算原始 R²
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    orig_model = xgb.XGBRegressor(**XGB_PARAMS)
    orig_model.fit(X_scaled, y)
    yp_orig = predict(orig_model, X_scaled)
    orig_r2 = calc_metrics(y, yp_orig)["R2"]

    # 打乱 N 次
    r2_shuffled = []
    logger.info(f"Y-randomization: {n} 次打乱 ...")
    for i in range(n):
        y_shuffled = np.random.RandomState(RANDOM_STATE + i + 1000).permutation(y)
        m = xgb.XGBRegressor(**XGB_PARAMS)
        m.fit(X_scaled, y_shuffled)
        yp = predict(m, X_scaled)
        r2_shuffled.append(calc_metrics(y_shuffled, yp)["R2"])
        if (i + 1) % 50 == 0:
            logger.info(f"  已完成 {i+1}/{n}")

    r2_shuffled = np.array(r2_shuffled)
    p_value = np.mean(r2_shuffled >= orig_r2)

    # 计算 cR²p（文献常用指标）
    mean_shuffled = r2_shuffled.mean()
    cr2p = orig_r2 * np.sqrt(orig_r2 - mean_shuffled) if orig_r2 > mean_shuffled else 0

    logger.info(f"Y-randomization 结果:")
    logger.info(f"  原始 R²={orig_r2:.4f}")
    logger.info(f"  打乱 R²: mean={mean_shuffled:.4f}, "
                f"max={r2_shuffled.max():.4f}, std={r2_shuffled.std():.4f}")
    logger.info(f"  p-value={p_value:.4f}, cR²p={cr2p:.4f}")

    df = pd.DataFrame({"iteration": range(1, n + 1), "r2_shuffled": r2_shuffled})
    df.to_csv(os.path.join(OUTPUT_DIR, "y_randomization.csv"), index=False)

    return df, orig_r2, p_value, cr2p


# ============================================================
# Bootstrap 置信区间
# ============================================================
def bootstrap_ci(X, y, feature_indices=None, n_iter=None):
    """
    Bootstrap 重采样：有放回采样训练 → 在原数据上评估 → 得 R² 分布
    报告 95% CI。
    """
    n = n_iter or N_BOOTSTRAP
    if feature_indices is not None:
        X = X[:, feature_indices]
    n_samples = len(y)

    r2_list = []
    mae_list = []
    logger.info(f"Bootstrap: {n} 次重采样 ...")
    rng = np.random.RandomState(RANDOM_STATE)

    for i in range(n):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        Xb, yb = X[idx], y[idx]

        scaler = StandardScaler()
        Xb_scaled = scaler.fit_transform(Xb)
        X_scaled = scaler.transform(X)

        m = xgb.XGBRegressor(**XGB_PARAMS)
        m.fit(Xb_scaled, yb)
        yp = predict(m, X_scaled)
        met = calc_metrics(y, yp)
        r2_list.append(met["R2"])
        mae_list.append(met["MAE"])
        if (i + 1) % 50 == 0:
            logger.info(f"  已完成 {i+1}/{n}")

    r2_arr = np.array(r2_list)
    mae_arr = np.array(mae_list)

    ci_r2 = np.percentile(r2_arr, [2.5, 97.5])
    ci_mae = np.percentile(mae_arr, [2.5, 97.5])

    logger.info(f"Bootstrap 结果:")
    logger.info(f"  R²:  mean={r2_arr.mean():.4f}, "
                f"95%CI=[{ci_r2[0]:.4f}, {ci_r2[1]:.4f}]")
    logger.info(f"  MAE: mean={mae_arr.mean():.4f}, "
                f"95%CI=[{ci_mae[0]:.4f}, {ci_mae[1]:.4f}]")

    df = pd.DataFrame({"iteration": range(1, n + 1),
                       "r2": r2_list, "mae": mae_list})
    df.to_csv(os.path.join(OUTPUT_DIR, "bootstrap_ci.csv"), index=False)

    return df, (ci_r2, ci_mae)


# ============================================================
# 适用域分析 — Williams Plot
# ============================================================
def williams_plot_data(X_train, X_test, y_train, y_test, model, scaler,
                       feature_indices=None):
    """
    计算 Williams plot 所需数据：
      - 标准化残差
      - 杠杆值 (hat values)

    返回每个数据集的 DataFrame。
    """
    if feature_indices is not None:
        X_train = X_train[:, feature_indices]
        X_test = X_test[:, feature_indices]

    n_train, p = X_train.shape

    def _compute(X, y, ds_name):
        # 标准化
        X_scaled = scaler.transform(X) if scaler else X
        y_pred = predict(model, X_scaled)
        residuals = y - y_pred

        # 标准化残差
        std_residuals = residuals / residuals.std(ddof=1)

        # 杠杆值: h_i = diag(X (X^T X)^{-1} X^T)
        Xt = np.asarray(X_scaled, dtype=float)
        # 健壮性: 标准化可能引入 NaN/inf(原数据含缺失), 且可能存在常数列
        Xt = np.nan_to_num(Xt, nan=0.0, posinf=0.0, neginf=0.0)
        if Xt.shape[1] > 1:
            col_const = np.all(Xt == Xt[0, :], axis=0)
            Xt = Xt[:, ~col_const]   # 去掉常数列, 保证条件数可控
        try:
            hat_matrix = Xt @ np.linalg.pinv(Xt.T @ Xt) @ Xt.T
            leverage = np.diag(hat_matrix)
        except np.linalg.LinAlgError:
            # 极端情况下退化为单位阵近似
            leverage = np.ones(Xt.shape[0]) / max(Xt.shape[0], 1)

        # 杠杆值阈值: 3*(p+1)/n（Williams 惯例；p 为描述符数，设计矩阵含截距共 p+1 个参数）
        h_star = LEVERAGE_THRESHOLD or 3 * (p + 1) / n_train

        # 标记异常：|标准化残差| > 3 或 leverage > h_star
        outlier = (np.abs(std_residuals) > 3) | (leverage > h_star)

        return pd.DataFrame({
            "dataset": ds_name,
            "y_true": y,
            "y_pred": y_pred,
            "residual": residuals,
            "std_residual": std_residuals,
            "leverage": leverage,
            "h_star": h_star,
            "outlier": outlier,
        })

    df_train = _compute(X_train, y_train, "train")
    df_test = _compute(X_test, y_test, "test")

    logger.info(f"Williams plot: h*={df_train['h_star'].iloc[0]:.4f}")
    logger.info(f"  train 异常点: {df_train['outlier'].sum()}/{len(df_train)}")
    logger.info(f"  test  异常点: {df_test['outlier'].sum()}/{len(df_test)}")

    df_all = pd.concat([df_train, df_test], ignore_index=True)
    df_all.to_csv(os.path.join(OUTPUT_DIR, "williams_plot.csv"), index=False)

    return df_all


if __name__ == "__main__":
    # 独立测试
    from preprocess import run_preprocess, extract_xy
    from feature_selection import select_features
    from modeling import train_xgboost

    df_train, df_val, df_test, desc_cols = run_preprocess()
    Xt, yt = extract_xy(df_train, desc_cols)
    Xte, yte = extract_xy(df_test, desc_cols)

    selected, _, _, _ = select_features(Xt, yt, desc_cols)
    feat_idx = [desc_cols.index(f) for f in selected]

    # Y-randomization
    y_randomization_test(Xt, yt, feat_idx)

    # Bootstrap
    bootstrap_ci(Xt, yt, feat_idx)
