"""
工具函数：VIF 计算、指标、日志 等
"""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from statsmodels.stats.outliers_influence import variance_inflation_factor
import logging
import sys

# ------------------------------------------------------------
# 日志
# ------------------------------------------------------------
def setup_logger(name="logbb_qspr"):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                         datefmt="%H:%M:%S"))
        logger.addHandler(h)
    return logger

logger = setup_logger()


# ------------------------------------------------------------
# 指标
# ------------------------------------------------------------
def calc_metrics(y_true, y_pred, n_features=None):
    """返回常用回归指标字典"""
    y_true, y_pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    n = len(y_true)
    p = n_features if n_features else 0
    # 调整 R²
    adj_r2 = 1 - (1 - r2) * (n - 1) / max(n - p - 1, 1)
    return {"R2": round(r2, 4), "R2_adj": round(adj_r2, 4),
            "MAE": round(mae, 4), "RMSE": round(rmse, 4), "N": n}


# ------------------------------------------------------------
# VIF
# ------------------------------------------------------------
def calc_vif(df):
    """计算 DataFrame 每列的 VIF"""
    X = df.values
    vif = pd.DataFrame({
        "feature": df.columns,
        "VIF": [variance_inflation_factor(X, i) for i in range(X.shape[1])]
    })
    return vif.sort_values("VIF", ascending=False)


def iterative_vif_removal(df, threshold=10.0):
    """迭代去除 VIF > threshold 的描述符"""
    remaining = df.copy()
    removed = []
    while True:
        vif = calc_vif(remaining)
        max_row = vif.iloc[0]
        if max_row["VIF"] <= threshold:
            break
        feat = max_row["feature"]
        remaining = remaining.drop(columns=[feat])
        removed.append(feat)
        logger.info(f"  VIF 去除: {feat} (VIF={max_row['VIF']:.1f})")
    logger.info(f"  VIF 筛选完成: 保留 {len(remaining.columns)} 个, "
                f"去除 {len(removed)} 个")
    return remaining, removed


# ------------------------------------------------------------
# 打描符自动识别
# ------------------------------------------------------------
def detect_descriptor_cols(df, id_col, smiles_col, logbb_col, f18_col):
    """自动识别描述符列（数值列中排除已知非描述符列）"""
    exclude = {id_col, smiles_col, logbb_col, f18_col}
    exclude.discard(None)
    candidates = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in candidates if c not in exclude]
