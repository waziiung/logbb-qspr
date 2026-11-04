"""
描述符预筛选（适配 Mordred 等高维描述符场景）

针对 p >> n 问题，在 SHAP 之前先做四轮粗筛：
  ① 去除常数/近零方差
  ② 去除缺失率过高的列
  ③ 高相关对去重（只留一个）
  ④ 互信息初筛

仅在训练集上做，然后同步应用到 val/test。
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from config import (
    PREFILTER_VAR_THRESHOLD,
    PREFILTER_NAN_THRESHOLD,
    PREFILTER_CORR_THRESHOLD,
    PREFILTER_MI_TOP_K,
    RANDOM_STATE,
)
from utils import logger


def _remove_low_variance(df, threshold=None):
    """去除方差 < threshold 的描述符"""
    thresh = threshold if threshold is not None else PREFILTER_VAR_THRESHOLD
    variances = df.var()
    low_var = variances[variances < thresh].index.tolist()
    if low_var:
        logger.info(f"  去除低方差: {len(low_var)} 个 (var < {thresh})")
        df = df.drop(columns=low_var)
    else:
        logger.info(f"  无低方差描述符 (var < {thresh})")
    return df


def _remove_high_nan(df, threshold=None):
    """
    缺失值处理。默认采用零填充（与验证实验一致），不删除高缺失列——
    因为部分 3D 类描述符（如 GETAWAY/BCUT）本身有较多 NaN，
    但其对 logBB 预测贡献显著，删除会损失信息。
    若需保守处理，可把 PREFILTER_NAN_THRESHOLD 调小并改为删除。
    """
    thresh = threshold if threshold is not None else PREFILTER_NAN_THRESHOLD
    remaining_nan = df.isna().sum().sum()
    if remaining_nan > 0:
        # 零填充（保持与互信息验证实验一致）
        df = df.fillna(0)
        logger.info(f"  零填充 NaN: {remaining_nan} 个 (阈值={thresh:.0%}, 不删除高缺失列)")
    return df


def _remove_high_correlation(df, threshold=None):
    """
    两两 Pearson 相关系数 > threshold 的，保留方差大的那一个。
    只算上三角，避免重复。

    返回 (df_filtered, removed_pairs)
    """
    thresh = threshold if threshold is not None else PREFILTER_CORR_THRESHOLD
    corr_matrix = df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    to_drop = set()
    removed_pairs = []

    for col in upper.columns:
        high_corr = upper[col][upper[col] > thresh].index.tolist()
        for other in high_corr:
            if col not in to_drop and other not in to_drop:
                # 保留方差大的
                var_col = df[col].var()
                var_other = df[other].var()
                if var_col >= var_other:
                    to_drop.add(other)
                else:
                    to_drop.add(col)
                removed_pairs.append((col, other))

    if to_drop:
        logger.info(f"  去除高相关: {len(to_drop)} 个 (|r| > {thresh}), "
                    f"涉及 {len(removed_pairs)} 对")
        df = df.drop(columns=list(to_drop))
    else:
        logger.info(f"  无高相关描述符 (|r| > {thresh})")

    return df


def _mutual_info_filter(df, y, top_k=None):
    """
    用互信息（MI）对 y 排序，保留 top_k 个描述符。
    MI 能捕捉非线性关系，比 Pearson 更适合 XGBoost 场景。
    """
    k = top_k if top_k is not None else PREFILTER_MI_TOP_K
    k = min(k, df.shape[1])

    X = df.values
    mi_scores = mutual_info_regression(X, y, random_state=RANDOM_STATE)
    idx_sorted = np.argsort(mi_scores)[::-1][:k]

    selected = df.columns[idx_sorted].tolist()
    logger.info(f"  互信息初筛: {df.shape[1]} → {len(selected)} (top {k})")

    return df[selected]


# ============================================================
# 主入口
# ============================================================
def prefilter_descriptors(X_train, feature_names, y_train):
    """
    四轮预筛选（仅在训练集上操作）。

    参数:
        X_train: np.ndarray, shape (n_samples, n_descriptors)
        feature_names: list[str], 描述符名
        y_train: np.ndarray, logBB 值

    返回:
        X_filtered: np.ndarray, 筛选后的训练集特征矩阵
        filtered_names: list[str], 筛选后的描述符名列表
        prefilter_info: dict, 每轮去除数等统计
    """
    logger.info("=" * 50)
    logger.info(f"描述符预筛选: {len(feature_names)} 个输入")

    df = pd.DataFrame(X_train, columns=feature_names)
    # 强制数值化：Mordred 可能返回 bool/对象列（如 Lipinski），
    # 不转 float 会导致后续 VIF(statsmodels) 报 isfinite 错误
    df = df.apply(pd.to_numeric, errors="coerce").astype(float)

    # ① 低方差
    df = _remove_low_variance(df)
    n1 = df.shape[1]

    # ② 高缺失
    df = _remove_high_nan(df)
    n2 = df.shape[1]

    # ③ 高相关
    df = _remove_high_correlation(df)
    n3 = df.shape[1]

    # ④ 互信息
    df = _mutual_info_filter(df, y_train)
    n4 = df.shape[1]

    logger.info(f"预筛选完成: {len(feature_names)} → "
                f"低方差后{n1} → 去NaN后{n2} → "
                f"去相关后{n3} → MI后{n4}")
    logger.info("=" * 50)

    info = {
        "input": len(feature_names),
        "after_low_var": n1,
        "after_nan": n2,
        "after_corr": n3,
        "after_mi": n4,
        "remaining_names": df.columns.tolist(),
    }

    return df.values, df.columns.tolist(), info


def apply_prefilter_to_test(X_test, feature_names, filtered_names):
    """
    把预筛选应用到测试集/验证集。
    只保留 filtered_names 中存在的列。
    """
    df = pd.DataFrame(X_test, columns=feature_names)
    available = [c for c in filtered_names if c in df.columns]
    return df[available].values, available
