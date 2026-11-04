"""
从 SMILES 计算分子描述符
========================

支持两种计算方式:
1. mordred (默认, ~1800 个描述符) — 需要安装 mordred
2. rdkit   (~200 个 2D 描述符)    — 需要安装 rdkit

若 mordred 未安装或计算失败，自动 fallback 到 RDKit。

功能:
- 自动检测 compound 列是否为 SMILES
- 支持缓存，避免重复计算
- 若 compound 列是化合物名（非 SMILES），可选 PubChem 查询
"""

import os
import pandas as pd
import numpy as np
from utils import logger

# ============================================================
# Numpy 2.x 兼容性补丁 (mordred 1.2.0 对 numpy 2.x 不兼容)
# ============================================================
# numpy 2.x 移除的旧别名，mordred 1.2.0 还在用
if not hasattr(np, "product"):
    np.product = np.prod
if not hasattr(np, "int"):
    np.int = np.int64
if not hasattr(np, "float"):
    np.float = np.float64
if not hasattr(np, "complex"):
    np.complex = np.complex128
if not hasattr(np, "bool"):
    np.bool = np.bool_
if not hasattr(np, "object"):
    np.object = np.object_
if not hasattr(np, "str"):
    np.str = np.str_


def is_smiles(s, sample_size=20):
    """
    检测一个 Series 是否包含 SMILES 字符串。
    判断标准: 前 sample_size 个非空值中，>50% 能被 RDKit 解析成功。
    """
    try:
        from rdkit import Chem
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
    except ImportError:
        raise ImportError(
            "需要安装 RDKit: pip install rdkit\n"
            "或 conda install -c conda-forge rdkit"
        )

    sample = s.dropna().astype(str).head(sample_size)
    if len(sample) == 0:
        return False
    n_valid = sum(1 for x in sample if Chem.MolFromSmiles(x) is not None)
    ratio = n_valid / len(sample)
    logger.info(f"  SMILES 检测: {n_valid}/{len(sample)} 解析成功 "
                f"({ratio*100:.0f}%)")
    return ratio > 0.5


def _parse_mols(smiles_series):
    """把 SMILES Series 解析成 (mol, original_index) 列表，记录有效/失败数"""
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    mols = []
    valid_idx = []
    n_failed = 0

    for idx, smi in smiles_series.items():
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            n_failed += 1
            continue
        mols.append(mol)
        valid_idx.append(idx)

    logger.info(f"  SMILES 解析: 成功 {len(mols)}, 失败 {n_failed}")
    return mols, valid_idx


def compute_rdkit_descriptors(smiles_series, source_name="SMILES"):
    """
    用 RDKit 计算所有 2D 描述符（约 200 个）

    Returns
    -------
    pd.DataFrame
        描述符 DataFrame，行与输入对齐
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    desc_list = Descriptors._descList
    desc_names = [name for name, _ in desc_list]
    n_desc = len(desc_list)
    logger.info(f"RDKit 共 {n_desc} 个 2D 描述符，开始计算...")

    results = {}
    n_done = 0

    for idx, smi in smiles_series.items():
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            results[idx] = [np.nan] * n_desc
            continue
        try:
            results[idx] = [func(mol) for _, func in desc_list]
        except Exception:
            results[idx] = [np.nan] * n_desc

        n_done += 1
        if n_done % 100 == 0:
            logger.info(f"  进度: {n_done}/{len(smiles_series)}")

    logger.info(f"RDKit 描述符计算完成: {n_desc} 个描述符")
    df_desc = pd.DataFrame.from_dict(results, orient="index",
                                     columns=desc_names)
    # 重新索引到原始顺序
    df_desc = df_desc.reindex(smiles_series.index)
    return df_desc


def compute_mordred_descriptors(smiles_series, source_name="SMILES",
                                 ignore_3d=True):
    """
    用 Mordred 计算 ~1800 个描述符

    Parameters
    ----------
    smiles_series : pd.Series
    source_name : str
    ignore_3d : bool
        True=只算 2D 描述符（快，~1800 个）
        False=包含 3D 描述符（慢，需要生成构象，~2000+ 个）

    Returns
    -------
    pd.DataFrame
    """
    try:
        from mordred import Calculator, descriptors as mordred_desc
    except ImportError:
        raise ImportError(
            "Mordred 未安装。安装方法:\n"
            "  pip install mordred --no-deps\n"
            "  (加 --no-deps 绕过 numpy 版本约束，实测 numpy 2.x 可用)\n"
            "或改用 RDKit: 在 config.py 设 DESCRIPTOR_METHOD = 'rdkit'"
        )

    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    # 初始化 Mordred 计算器
    calc = Calculator(mordred_desc, ignore_3D=ignore_3d)
    n_desc = len(calc.descriptors)
    logger.info(f"Mordred 共 {n_desc} 个描述符 (ignore_3D={ignore_3d})，开始计算...")

    # 解析 SMILES
    mols, valid_idx = _parse_mols(smiles_series)
    if not mols:
        raise RuntimeError("没有有效的 SMILES 可计算")

    # 批量计算 (nproc=1 关闭多进程，避免子进程中 numpy 2.x 兼容性问题)
    logger.info(f"  计算 {len(mols)} 个分子的 Mordred 描述符...")
    try:
        df_desc = calc.pandas(mols, nproc=1)
    except Exception as e:
        logger.error(f"Mordred 计算失败: {e}")
        raise

    # 处理 Mordred 输出的特殊类型
    # Mordred 可能返回字符串（错误信息）、Missing 值、布尔值、或数值
    logger.info("  处理 Mordred 输出格式...")
    for col in df_desc.columns:
        # 先把布尔值和字符串 "True"/"False" 转为 1/0
        if df_desc[col].dtype == object or df_desc[col].dtype == bool:
            mapping = {True: 1, False: 0, "True": 1, "False": 0,
                       "true": 1, "false": 0, "TRUE": 1, "FALSE": 0}
            df_desc[col] = df_desc[col].replace(mapping)
        df_desc[col] = pd.to_numeric(df_desc[col], errors="coerce")

    # 设置索引
    df_desc.index = valid_idx
    # 重新索引到原始顺序（失败的行用 NaN 填充）
    df_desc = df_desc.reindex(smiles_series.index)

    # 统计
    n_valid_desc = df_desc.notna().sum().sum()
    n_total = df_desc.shape[0] * df_desc.shape[1]
    logger.info(f"Mordred 描述符计算完成: {df_desc.shape[1]} 个描述符, "
                f"有效率 {n_valid_desc/n_total*100:.1f}%")

    return df_desc


def compute_descriptors(smiles_series, source_name="SMILES",
                         method="mordred"):
    """
    根据 method 选择描述符计算方式

    Parameters
    ----------
    smiles_series : pd.Series
    source_name : str
    method : str
        "mordred" — ~1800 个（默认）
        "rdkit"   — ~200 个
        "auto"    — 优先 mordred，失败则 rdkit

    Returns
    -------
    pd.DataFrame
    """
    if method in ("mordred", "auto"):
        try:
            return compute_mordred_descriptors(smiles_series, source_name)
        except ImportError as e:
            if method == "auto":
                logger.warning(f"Mordred 不可用，自动降级到 RDKit")
                logger.warning(f"  (原因: {e})")
                logger.warning(f"  如需更多描述符: pip install mordred --no-deps")
                return compute_rdkit_descriptors(smiles_series, source_name)
            else:
                raise
        except Exception as e:
            if method == "auto":
                logger.warning(f"Mordred 计算失败，自动降级到 RDKit")
                logger.warning(f"  (原因: {e})")
                return compute_rdkit_descriptors(smiles_series, source_name)
            else:
                raise
    elif method == "rdkit":
        return compute_rdkit_descriptors(smiles_series, source_name)
    else:
        raise ValueError(f"未知 DESCRIPTOR_METHOD: '{method}'，"
                         f"可选: 'mordred', 'rdkit', 'auto'")


def fetch_smiles_from_pubchem(names, batch_delay=0.3):
    """
    通过 PubChem 查询化合物名 → SMILES

    注意: 需要联网，1000 个化合物可能需要 5-10 分钟。
    失败的查询返回 None。
    """
    try:
        import pubchempy as pcp
    except ImportError:
        raise ImportError(
            "需要安装 pubchempy: pip install pubchempy"
        )

    import time
    smiles_list = []
    n_ok = 0
    n_fail = 0
    total = len(names)

    for i, (idx, name) in enumerate(names.items()):
        try:
            compounds = pcp.get_compounds(str(name), "name")
            if compounds:
                smi = compounds[0].canonical_smiles
                smiles_list.append(smi)
                n_ok += 1
            else:
                smiles_list.append(None)
                n_fail += 1
        except Exception:
            smiles_list.append(None)
            n_fail += 1

        if (i + 1) % 50 == 0:
            logger.info(f"  PubChem 查询进度: {i+1}/{total} "
                        f"(成功 {n_ok}, 失败 {n_fail})")
        time.sleep(batch_delay)

    logger.info(f"PubChem 查询完成: 成功 {n_ok}, 失败 {n_fail}")
    return pd.Series(smiles_list, index=names.index)


def run_compute_descriptors(df, source_col="compound",
                            smiles_col=None,
                            cache_path=None,
                            use_pubchem_fallback=False,
                            method="mordred"):
    """
    完整描述符计算流程

    Parameters
    ----------
    df : pd.DataFrame
        原始数据
    source_col : str
        化合物列名（可能是 SMILES 或化合物名）
    smiles_col : str or None
        如果数据已有 SMILES 列，指定列名（优先用这个）
    cache_path : str or None
        缓存路径，若存在则直接加载，避免重复计算
    use_pubchem_fallback : bool
        compound 列不是 SMILES 时，是否用 PubChem 查询
    method : str
        描述符计算方式: "mordred" / "rdkit" / "auto"

    Returns
    -------
    pd.DataFrame
        包含原始列 + 描述符列的 DataFrame
    """
    # 1. 检查缓存
    if cache_path and os.path.exists(cache_path):
        logger.info(f"加载已缓存的描述符数据: {cache_path}")
        df_cached = pd.read_csv(cache_path)
        logger.info(f"  缓存数据: {df_cached.shape[0]} 行, "
                    f"{df_cached.shape[1]} 列")
        return df_cached

    # 2. 确定 SMILES 来源
    if smiles_col and smiles_col in df.columns:
        logger.info(f"使用已有 SMILES 列: '{smiles_col}'")
        smiles_series = df[smiles_col]
        source_name = smiles_col
    elif source_col in df.columns:
        logger.info(f"检测 '{source_col}' 列内容是否为 SMILES ...")
        if is_smiles(df[source_col]):
            logger.info(f"  '{source_col}' 列是 SMILES，直接计算描述符")
            smiles_series = df[source_col]
            source_name = source_col
        elif use_pubchem_fallback:
            logger.info(f"  '{source_col}' 不是 SMILES，尝试 PubChem 查询...")
            smiles_series = fetch_smiles_from_pubchem(df[source_col])
            source_name = "SMILES_pubchem"
            df = df.copy()
            df[source_name] = smiles_series
        else:
            raise ValueError(
                f"\n{'='*60}\n"
                f"错误: '{source_col}' 列不是 SMILES 格式。\n\n"
                f"解决办法（三选一）:\n"
                f"  1. 在 CSV 里加一列 SMILES，并在 config.py 设:\n"
                f"       SMILES_COL = '你的SMILES列名'\n"
                f"  2. 在 config.py 设:\n"
                f"       COMPUTE_DESCRIPTORS_PUBCHEM = True\n"
                f"     (联网查询化合物名 → SMILES，较慢)\n"
                f"  3. 用预先算好的描述符 CSV 替换原数据\n"
                f"{'='*60}"
            )
    else:
        raise ValueError(
            f"找不到化合物列: '{source_col}' 或 SMILES 列: '{smiles_col}'\n"
            f"CSV 实际列: {list(df.columns)}"
        )

    # 3. 计算描述符
    logger.info(f"描述符计算方式: {method}")
    df_desc = compute_descriptors(smiles_series, source_name, method=method)

    # 4. 合并
    df_out = pd.concat([df, df_desc], axis=1)
    logger.info(f"合并后数据: {df_out.shape[0]} 行, {df_out.shape[1]} 列 "
                f"(原 {df.shape[1]} 列 + {df_desc.shape[1]} 个描述符)")

    # 5. 缓存
    if cache_path:
        cache_dir = os.path.dirname(cache_path)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        df_out.to_csv(cache_path, index=False)
        logger.info(f"描述符已缓存到: {cache_path}")
        logger.info(f"  下次运行会直接加载缓存，无需重复计算")
        logger.info(f"  如需重新计算，删除该文件即可")

    return df_out


if __name__ == "__main__":
    # 独立测试
    from config import (DATA_PATH, ID_COL, SMILES_COL, LOGBB_COL,
                         OUTPUT_DIR, COMPUTE_DESCRIPTORS_SOURCE,
                         COMPUTE_DESCRIPTORS_PUBCHEM, DESCRIPTOR_CACHE,
                         DESCRIPTOR_METHOD)

    df = pd.read_csv(DATA_PATH)
    print(f"加载: {df.shape}")
    print(f"列名: {list(df.columns)}")

    out = run_compute_descriptors(
        df,
        source_col=COMPUTE_DESCRIPTORS_SOURCE,
        smiles_col=SMILES_COL if SMILES_COL in df.columns else None,
        cache_path=DESCRIPTOR_CACHE,
        use_pubchem_fallback=COMPUTE_DESCRIPTORS_PUBCHEM,
        method=DESCRIPTOR_METHOD,
    )
    print(f"\n输出: {out.shape}")
    print(f"前 10 列: {list(out.columns[:10])}")
    print(f"后 5 列: {list(out.columns[-5:])}")
