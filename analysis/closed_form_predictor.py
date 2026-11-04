# -*- coding: utf-8 -*-
"""Standalone reference implementation of the closed-form logBB formula.

Reads Table_S4_piecewise_weights.csv (segment boundaries + weights) and predicts
logBB from a dictionary of the ten descriptor values. Includes a self-test that
reproduces all 86 test-set predictions of the trained model.

Usage:
    python closed_form_predictor.py                 # runs the self-test
    python closed_form_predictor.py --smiles "..."  # needs Mordred installed
"""
import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S4_DEFAULT = os.path.join(HERE, "..", "paper_supplements", "Table_S4_piecewise_weights.csv")

# The ten descriptors, in the order used by the model.
DESCRIPTORS = [
    "LIT_TPSA", "MDEO-11", "LIT_SMR_VSA1", "BCUTare-1l", "LIT_PEOE_VSA8",
    "MATS1se", "LIT_SMR_VSA5", "LIT_HalogenCount", "Xp-0dv",
    "LIT_NumAliphaticCarbocycles",
]
INTERCEPT = -0.2692300524

# Categorical descriptors (levels are integers); everything else is continuous.
CATEGORICAL = {"LIT_HalogenCount", "LIT_NumAliphaticCarbocycles"}


def load_segments(s4_path):
    segs = {}
    with open(s4_path, encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            segs.setdefault(row["descriptor"], []).append(row)
    return segs


def predict(values, segments, train_ranges):
    """values: dict descriptor -> float or None (None = missing)."""
    total = INTERCEPT
    for desc in DESCRIPTORS:
        v = values.get(desc)
        lo_t, hi_t = train_ranges[desc]
        for row in segments[desc]:
            rng = row["range_readable"]
            if "缺失" in rng:
                if v is None or v < lo_t or v > hi_t:
                    total += float(row["weight"])
                    break
            elif rng.startswith("分类水平"):
                if v is not None and v == float(rng.split("分类水平")[1].strip()):
                    total += float(row["weight"])
                    break
            elif " ≤ x <= " in rng:          # first segment: closed at training minimum
                lo, hi = rng.split(" ≤ x <= ")
                if v is not None and float(lo) <= v <= float(hi):
                    total += float(row["weight"])
                    break
            else:                             # left-open, right-closed
                lo, hi = rng.split(" < x <= ")
                if v is not None and float(lo) < v <= float(hi):
                    total += float(row["weight"])
                    break
        else:
            raise ValueError(f"No segment matches descriptor {desc} (value={v})")
    return total


def self_test(s4_path, qspr_root):
    import pandas as pd
    te = pd.read_csv(os.path.join(qspr_root, "output", "test_combined.csv"))
    saved = pd.read_csv(os.path.join(qspr_root, "output",
                                     "top10_formula_test_predictions.csv"))
    tr = pd.read_csv(os.path.join(qspr_root, "output", "train_combined.csv"))
    train_ranges = {}
    for desc in DESCRIPTORS:
        col = pd.to_numeric(tr[desc], errors="coerce")
        train_ranges[desc] = (col.min(), col.max())
    segments = load_segments(s4_path)
    devs = []
    for i in range(len(te)):
        vals = {}
        for desc in DESCRIPTORS:
            v = te[desc].iloc[i]
            vals[desc] = None if pd.isna(v) else float(v)
        p = predict(vals, segments, train_ranges)
        devs.append(abs(p - float(saved["logBB_pred"].iloc[i])))
    dev = max(devs)
    print(f"Self-test: {len(te)} test compounds, max |hand-calc - model| = {dev:.2e}")
    assert dev < 1e-8, "closed-form implementation deviates from the trained model"
    print("PASS: the standalone implementation reproduces the trained model.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s4", default=os.path.join(
        HERE, "..", "paper_supplements",
        "Table_S4_piecewise_weights.csv"))
    ap.add_argument("--qspr", default=os.path.dirname(HERE))
    args = ap.parse_args()
    s4 = os.path.abspath(args.s4)
    if not os.path.exists(s4):
        # fallback: repository copy
        s4 = os.path.join(HERE, "..", "paper_supplements", "Table_S4_piecewise_weights.csv")
    self_test(s4, os.path.abspath(args.qspr))


if __name__ == "__main__":
    main()
