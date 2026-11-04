# -*- coding: utf-8 -*-
"""Export Table S7 (nested cross-validation) as a single CSV.

Table S7 in the Supporting Information has six rows: three models x two
partition schemes (shuffled and non-shuffled 5-fold). The underlying numbers
live in two separate files produced by analysis/nested_cv_and_paired_bootstrap.py
and analysis/... respectively:

    paper_supplements/nested_cv_results.csv           -> Shuffled 5-fold
    paper_supplements/nested_cv_results_noshuffle.csv -> Non-shuffled 5-fold

This script merges them into the exact layout printed in the SI, keeping both
the formatted "mean +/- SD" strings and the raw numeric columns so the table can
be re-plotted or re-tested without re-running the cross-validation.

Usage
-----
    python analysis/export_table_s7.py
    python analysis/export_table_s7.py --out-dir /tmp/check
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SUPP_DIR = os.path.join(ROOT, "paper_supplements")

MODEL_LABEL = {
    "formula": "Closed-form formula",
    "xgboost": "XGBoost",
    "ebm": "EBM",
}

PARTITIONS = (
    ("Shuffled 5-fold", "nested_cv_results.csv"),
    ("Non-shuffled 5-fold", "nested_cv_results_noshuffle.csv"),
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=SUPP_DIR,
                    help="output directory (default: paper_supplements/)")
    args = ap.parse_args()

    rows = []
    for partition, filename in PARTITIONS:
        df = pd.read_csv(os.path.join(SUPP_DIR, filename))
        for _, r in df.iterrows():
            rows.append({
                "Model": MODEL_LABEL.get(r["model"], r["model"]),
                "Partition": partition,
                "Fixed feature set (R2)": f"{r['fixed_mean']:.4f} ± {r['fixed_sd']:.4f}",
                "Nested selection (R2)": f"{r['nested_mean']:.4f} ± {r['nested_sd']:.4f}",
                "Delta": f"{r['selection_bias']:+.4f}",
                "fixed_mean": round(float(r["fixed_mean"]), 4),
                "fixed_sd": round(float(r["fixed_sd"]), 4),
                "nested_mean": round(float(r["nested_mean"]), 4),
                "nested_sd": round(float(r["nested_sd"]), 4),
                "selection_bias": round(float(r["selection_bias"]), 4),
            })

    out = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "Table_S7_nested_cv.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")

    print(out[["Model", "Partition", "Fixed feature set (R2)",
               "Nested selection (R2)", "Delta"]].to_string(index=False))
    print(f"\nwritten -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
