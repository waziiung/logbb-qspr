"""审计当前 train/validation/test 是否存在结构重叠。

用法示例：
    python run_data_audit.py --train output/train_combined.csv \
        --validation output/val_combined.csv --test output/test_combined.csv

审计结果只用于发现划分问题，不会修改原始数据。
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

from modeling_optimization import audit_split_overlap


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--smiles-col", default="SMILES")
    parser.add_argument("--output", type=Path, default=Path(_ROOT) / "output/split_overlap_audit.csv")
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    validation = pd.read_csv(args.validation)
    test = pd.read_csv(args.test)
    result = audit_split_overlap(train, validation, test, smiles_col=args.smiles_col)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(result.to_string(index=False))
    print(f"\n审计结果已保存到: {args.output}")


if __name__ == "__main__":
    main()

