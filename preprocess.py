"""
数据预处理：加载、清洗、分层划分、保存
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from utils import logger, detect_descriptor_cols
from config import (
    DATA_PATH, OUTPUT_DIR,
    ID_COL, SMILES_COL, LOGBB_COL, F18_COL,
    F18_DETECT_FROM,
    TEST_SIZE, VAL_SIZE, RANDOM_STATE,
    F18_STRATIFY, LOGBB_STRATIFY,
    LOGBB_BINS, LOGBB_BIN_LABELS,
    COMPUTE_DESCRIPTORS, COMPUTE_DESCRIPTORS_SOURCE,
    COMPUTE_DESCRIPTORS_PUBCHEM, DESCRIPTOR_CACHE,
    DESCRIPTOR_METHOD,
)


def detect_f18(df):
    """
    如果数据里没有单独的 F18 列，从化合物名或 SMILES 中自动检测。
    18F 常见写法: [18F], 18F-, 18F], [F-18], F18
    """
    import re
    source_col = F18_DETECT_FROM
    if source_col is None:
        return df

    if source_col not in df.columns:
        logger.warning(f"F18_DETECT_FROM='{source_col}' 但数据中没有此列，跳过 18F 检测")
        return df

    logger.info(f"从 '{source_col}' 列自动检测 18F ...")
    pattern = re.compile(r"18F|F-?18|\[18F\]|\[F-?18\]", re.IGNORECASE)
    df[F18_COL] = df[source_col].astype(str).str.contains(pattern).astype(int)
    n_f18 = df[F18_COL].sum()
    logger.info(f"  检测到 {n_f18} 个含 18F 的化合物, "
                f"{len(df) - n_f18} 个不含")
    return df


def load_data(path=None):
    """加载 CSV，返回 df"""
    p = path or DATA_PATH
    if not os.path.exists(p):
        raise FileNotFoundError(f"数据文件不存在: {p}\n"
                                f"请把 CSV 放到此路径，或修改 config.py 中的 DATA_PATH")
    df = pd.read_csv(p)
    logger.info(f"加载数据: {df.shape[0]} 行, {df.shape[1]} 列")
    return df


def clean_data(df):
    """去除 logBB 空值，打印缺失统计"""
    n_before = len(df)
    n_missing = df[LOGBB_COL].isna().sum()
    df_clean = df.dropna(subset=[LOGBB_COL]).copy()
    logger.info(f"去除 logBB 空值: {n_missing} 条 → 保留 {len(df_clean)} 条")

    # 打印 logBB 分布
    logger.info(f"logBB 分布: min={df_clean[LOGBB_COL].min():.3f}, "
                f"max={df_clean[LOGBB_COL].max():.3f}, "
                f"mean={df_clean[LOGBB_COL].mean():.3f}, "
                f"std={df_clean[LOGBB_COL].std():.3f}")
    return df_clean


def build_stratify_label(df):
    """
    构造分层标签。
    - 如果 F18_STRATIFY=True 且 LOGBB_STRATIFY=True:
         组合两层 → 如 "0_low", "1_medium", ...
    - 如果只开一个，只用那个
    - 都关 → None（普通随机划分）
    """
    labels = None

    if F18_STRATIFY and LOGBB_STRATIFY:
        df = df.copy()
        if F18_COL and F18_COL in df.columns:
            df["_f18_flag"] = df[F18_COL].astype(int).astype(str)
        else:
            raise KeyError(f"F18_STRATIFY=True 但缺少列 '{F18_COL}'")
        df["_logbb_bin"] = pd.cut(df[LOGBB_COL], bins=LOGBB_BINS,
                                   labels=LOGBB_BIN_LABELS)
        labels = df["_f18_flag"] + "_" + df["_logbb_bin"].astype(str)
        logger.info(f"分层标签 (18F × logBB 区间):\n{labels.value_counts().to_string()}")
    elif F18_STRATIFY:
        if F18_COL and F18_COL in df.columns:
            labels = df[F18_COL].astype(int)
        else:
            raise KeyError(f"F18_STRATIFY=True 但缺少列 '{F18_COL}'")
    elif LOGBB_STRATIFY:
        labels = pd.cut(df[LOGBB_COL], bins=LOGBB_BINS,
                        labels=LOGBB_BIN_LABELS)

    return labels


def split_data(df):
    """
    分层划分为 train / val / test。
    返回三个 DataFrame。
    """
    strat_labels = build_stratify_label(df)

    # 第一步：train+val ←→ test
    df_trainval, df_test = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=strat_labels
    )

    # 第二步：train ←→ val（从 trainval 中切）
    if F18_STRATIFY and LOGBB_STRATIFY:
        tv_labels = build_stratify_label(df_trainval)
    elif F18_STRATIFY:
        tv_labels = df_trainval[F18_COL].astype(int) if F18_COL else None
    elif LOGBB_STRATIFY:
        tv_labels = pd.cut(df_trainval[LOGBB_COL], bins=LOGBB_BINS,
                           labels=LOGBB_BIN_LABELS)
    else:
        tv_labels = None

    # val_size 相对于原始训练集的比例需要转换
    val_size_relative = VAL_SIZE / (1 - TEST_SIZE)

    df_train, df_val = train_test_split(
        df_trainval, test_size=val_size_relative, random_state=RANDOM_STATE,
        stratify=tv_labels
    )

    logger.info(f"划分完成: train={len(df_train)}, val={len(df_val)}, "
                f"test={len(df_test)}")

    # 各集合 logBB 分布
    for name, d in [("train", df_train), ("val", df_val), ("test", df_test)]:
        logger.info(f"  {name}: logBB mean={d[LOGBB_COL].mean():.3f} "
                    f"std={d[LOGBB_COL].std():.3f}")

    return df_train, df_val, df_test


def extract_xy(df, desc_cols):
    """从 df 提取 X（描述符）和 y（logBB）"""
    missing = [c for c in desc_cols if c not in df.columns]
    if missing:
        raise KeyError(f"以下描述符列不在数据中: {missing[:5]}...")
    X = df[desc_cols].values.astype(np.float64)
    y = df[LOGBB_COL].values.astype(np.float64).ravel()
    return X, y


def save_splits(df_train, df_val, df_test):
    """保存划分结果到 CSV"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df_train.to_csv(os.path.join(OUTPUT_DIR, "train.csv"), index=False)
    df_val.to_csv(os.path.join(OUTPUT_DIR, "val.csv"), index=False)
    df_test.to_csv(os.path.join(OUTPUT_DIR, "test.csv"), index=False)
    logger.info(f"划分结果已保存到 {OUTPUT_DIR}/")


def run_preprocess(data_path=None):
    """完整预处理流水线，返回 (df_train, df_val, df_test, desc_cols)"""
    df = load_data(data_path)

    # 自动计算描述符（如果开启且数据里没有描述符列）
    if COMPUTE_DESCRIPTORS:
        from compute_descriptors import run_compute_descriptors
        logger.info(f"自动计算分子描述符 (方法: {DESCRIPTOR_METHOD})...")
        df = run_compute_descriptors(
            df,
            source_col=COMPUTE_DESCRIPTORS_SOURCE,
            smiles_col=SMILES_COL if SMILES_COL in df.columns else None,
            cache_path=DESCRIPTOR_CACHE,
            use_pubchem_fallback=COMPUTE_DESCRIPTORS_PUBCHEM,
            method=DESCRIPTOR_METHOD,
        )

    df = clean_data(df)

    # 自动检测 18F（如果配置了）
    df = detect_f18(df)

    desc_cols = detect_descriptor_cols(df, ID_COL, SMILES_COL,
                                       LOGBB_COL, F18_COL)
    logger.info(f"检测到 {len(desc_cols)} 个描述符列")

    df_train, df_val, df_test = split_data(df)
    save_splits(df_train, df_val, df_test)

    return df_train, df_val, df_test, desc_cols


if __name__ == "__main__":
    run_preprocess()
