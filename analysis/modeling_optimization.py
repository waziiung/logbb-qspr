"""可复用的 QSPR 建模安全组件。

本文件集中放置本项目中容易产生隐性偏差的步骤，供主流程和验证脚本调用：

* 结构分组划分，避免同一 canonical SMILES 跨 train/validation/test；
* 只用训练集拟合分箱边界；
* 将缺失值、训练范围外的值分别编码；
* 统一主模型与 Bootstrap/Y-randomization 的 EBM 配置；
* 计算包含截距项的 Williams leverage 阈值。

这些函数不会读取测试集来选择描述符、分箱边界或超参数。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def canonicalize_smiles(smiles: pd.Series) -> pd.Series:
    """将 SMILES 规范化；RDKit 不可用或字符串无效时保留稳定的原字符串。"""
    try:
        from rdkit import Chem  # type: ignore
    except Exception:
        # 允许在没有 RDKit 的环境中完成数据审计；正式建模建议安装 RDKit。
        return smiles.astype("string").str.strip()

    def _one(value: object) -> str:
        if pd.isna(value):
            return ""
        text = str(value).strip()
        mol = Chem.MolFromSmiles(text)
        return Chem.MolToSmiles(mol, canonical=True) if mol is not None else text

    return smiles.map(_one).astype("string")


def audit_split_overlap(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    smiles_col: str = "SMILES",
) -> pd.DataFrame:
    """报告三个数据集之间的 canonical SMILES 重叠。"""
    def _valid_smiles(frame: pd.DataFrame) -> set[str]:
        values = canonicalize_smiles(frame[smiles_col]).dropna().astype(str)
        return {value.strip() for value in values if value.strip()}

    sets = {
        "train": _valid_smiles(train),
        "validation": _valid_smiles(validation),
        "test": _valid_smiles(test),
    }
    rows = []
    names = list(sets)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = sorted(sets[left] & sets[right])
            rows.append(
                {
                    "left": left,
                    "right": right,
                    "n_overlap": len(overlap),
                    "overlap_smiles": " | ".join(overlap),
                }
            )
    return pd.DataFrame(rows)


def grouped_train_validation_test_split(
    data: pd.DataFrame,
    group_col: str = "SMILES",
    test_size: float = 0.15,
    validation_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按结构组划分数据，避免同一组进入不同数据集。

    ``group_col`` 可以是 canonical SMILES、母体化合物 ID 或 scaffold。若使用
    原始 SMILES，函数会先规范化以减少同一结构不同写法造成的重复。
    """
    from sklearn.model_selection import GroupShuffleSplit

    if not 0 < test_size < 1 or not 0 < validation_size < 1:
        raise ValueError("test_size 和 validation_size 必须在 0 与 1 之间")
    if test_size + validation_size >= 1:
        raise ValueError("test_size + validation_size 必须小于 1")

    work = data.copy()
    if group_col.upper() == "SMILES":
        groups = canonicalize_smiles(work[group_col])
    else:
        groups = work[group_col].astype("string")
    if groups.isna().any() or (groups == "").any():
        raise ValueError("分组列包含缺失或空值，无法保证结构独立性")

    first = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_val_idx, test_idx = next(first.split(work, groups=groups))
    train_val = work.iloc[train_val_idx].copy()
    test = work.iloc[test_idx].copy()
    relative_val_size = validation_size / (1.0 - test_size)
    second = GroupShuffleSplit(
        n_splits=1, test_size=relative_val_size, random_state=random_state + 1
    )
    train_idx, val_idx = next(second.split(train_val, groups=groups.iloc[train_val_idx]))
    train = train_val.iloc[train_idx].copy()
    validation = train_val.iloc[val_idx].copy()
    return train.reset_index(drop=True), validation.reset_index(drop=True), test.reset_index(drop=True)


def grouped_cv_splits(
    data: pd.DataFrame,
    smiles_col: str = "SMILES",
    n_splits: int = 5,
):
    """生成结构分组的 CV 索引，避免相同 canonical SMILES 跨折。"""
    from sklearn.model_selection import GroupKFold

    if smiles_col not in data.columns:
        raise KeyError(f"缺少用于分组交叉验证的列: {smiles_col}")
    groups = canonicalize_smiles(data[smiles_col]).astype("string")
    # 空 SMILES 各自作为不同组，避免它们被错误地并成同一化合物。
    missing = groups.isna() | groups.str.strip().eq("")
    if missing.any():
        groups = groups.copy()
        groups.loc[missing] = [f"__missing_smiles_row_{i}" for i in data.index[missing]]
    unique_groups = int(groups.nunique())
    folds = min(int(n_splits), unique_groups)
    if folds < 2:
        raise ValueError("至少需要两个不同结构组才能进行 group CV")
    return list(GroupKFold(n_splits=folds).split(data, groups=groups))


@dataclass
class SafeQuantileBinner:
    """只用训练集拟合的安全分箱器。

    返回的编码约定为：0=缺失，1=低于训练范围，2..k+1=正常分箱，
    k+2=高于训练范围。这样域外值不会被误当成缺失值。
    """

    n_bins: int = 4
    edges_: Optional[np.ndarray] = None

    def fit(self, values: Iterable[object]) -> "SafeQuantileBinner":
        numeric = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(float)
        finite = numeric[np.isfinite(numeric)]
        if finite.size == 0:
            self.edges_ = np.array([], dtype=float)
            return self
        quantiles = np.linspace(0, 1, self.n_bins + 1)
        edges = np.unique(np.quantile(finite, quantiles))
        self.edges_ = edges.astype(float)
        return self

    def transform(self, values: Iterable[object]) -> np.ndarray:
        if self.edges_ is None:
            raise RuntimeError("必须先对训练集调用 fit")
        numeric = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(float)
        out = np.zeros(numeric.shape, dtype=int)  # 0: missing
        finite_mask = np.isfinite(numeric)
        if self.edges_.size < 2:
            out[finite_mask] = 2
            return out
        low = finite_mask & (numeric < self.edges_[0])
        high = finite_mask & (numeric > self.edges_[-1])
        inside = finite_mask & ~low & ~high
        out[low] = 1
        out[high] = len(self.edges_) + 1
        # searchsorted 的结果从 0 开始，因此正常分箱从编码 2 开始。
        out[inside] = np.searchsorted(self.edges_[1:-1], numeric[inside], side="right") + 2
        return out


def williams_threshold(n_train: int, n_descriptors: int) -> float:
    """计算包含截距项的 Williams 杠杆阈值。"""
    if n_train <= 0 or n_descriptors < 0:
        raise ValueError("样本数和描述符数不合法")
    return 3.0 * (n_descriptors + 1) / float(n_train)


def make_ebm(random_state: int = 42, feature_names: Optional[Sequence[str]] = None):
    """返回主模型、Bootstrap 与 Y-randomization 共用的 EBM 配置。"""
    from interpret.glassbox import ExplainableBoostingRegressor

    kwargs = dict(
        interactions=10,
        max_rounds=2000,
        learning_rate=0.01,
        outer_bags=8,
        min_samples_leaf=5,
        random_state=random_state,
    )
    if feature_names is not None:
        kwargs["feature_names"] = list(feature_names)
    return ExplainableBoostingRegressor(**kwargs)


def run_y_randomization(
    X: pd.DataFrame,
    y: pd.Series,
    fit_pipeline: Callable[[pd.DataFrame, pd.Series], object],
    predict: Callable[[object, pd.DataFrame], np.ndarray],
    n_runs: int = 100,
    random_state: int = 42,
) -> pd.DataFrame:
    """随机化标签并重新调用完整 fit_pipeline。

    ``fit_pipeline`` 应在每次调用中重新完成训练集内的特征选择、分箱和调参，
    避免把真实标签筛选出的特征固定下来造成信息泄漏。
    """
    rng = np.random.default_rng(random_state)
    rows = []
    for run in range(n_runs):
        shuffled = pd.Series(rng.permutation(np.asarray(y)), index=y.index)
        model = fit_pipeline(X, shuffled)
        pred = np.asarray(predict(model, X), dtype=float)
        target = shuffled.to_numpy(float)
        ss_res = np.sum((target - pred) ** 2)
        ss_tot = np.sum((target - target.mean()) ** 2)
        rows.append({"run": run + 1, "r2": 1.0 - ss_res / ss_tot if ss_tot else np.nan})
    return pd.DataFrame(rows)

