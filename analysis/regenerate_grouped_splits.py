"""按结构组重新生成独立的 train/validation/test 划分。

默认输出到 ``output/grouped_splits``，不会覆盖现有的 train/val/test 文件。
如果数据中有同一母体的不同同位素/盐形式，应将 ``--group-col`` 换成
项目中定义的母体化合物或 scaffold 列，以实现更严格的外部泛化评估。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Allow "from modeling_optimization import ..." when this script is run from anywhere.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import pandas as pd

from modeling_optimization import audit_split_overlap, grouped_train_validation_test_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path, default=Path(_ROOT) / "output/data_with_descriptors_combined.csv"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path(_ROOT) / "output/grouped_splits"
    )
    parser.add_argument("--group-col", default="SMILES")
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--validation-size", type=float, default=0.15)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    train, validation, test = grouped_train_validation_test_split(
        data,
        group_col=args.group_col,
        test_size=args.test_size,
        validation_size=args.validation_size,
        random_state=args.random_state,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(args.output_dir / "train_combined.csv", index=False)
    validation.to_csv(args.output_dir / "val_combined.csv", index=False)
    test.to_csv(args.output_dir / "test_combined.csv", index=False)

    overlap = audit_split_overlap(train, validation, test, "SMILES")
    overlap.to_csv(
        args.output_dir / "split_overlap_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(f"train/validation/test = {len(train)}/{len(validation)}/{len(test)}")
    print(overlap.to_string(index=False))
    print(f"\n分组划分已保存到: {args.output_dir}")


if __name__ == "__main__":
    main()

