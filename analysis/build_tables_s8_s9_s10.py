# -*- coding: utf-8 -*-
"""Build Tables S8, S9 and S10 of the Supporting Information.

Table S8  per-compound predictions of the three models on the test set
Table S9  raw descriptor values of the test compounds for the final 10 descriptors
Table S10 a single worked example showing the closed-form formula by hand

The script is self-checking: every table is validated against the published
numbers before it is written.

    Assertion 1  S8 predictions must reproduce the Test rows of Table 3
                 (formula / XGBoost / EBM R^2, MAE, RMSE).
    Assertion 2  S9 descriptor values combined with the S4 piecewise weights
                 must reproduce the logBB_calc column of S8 to < 1e-8.
    Assertion 3  The worked example (intercept + sum of segment weights) must
                 equal the model prediction for that compound to < 1e-6.

Usage
-----
    python analysis/build_tables_s8_s9_s10.py                # writes to paper_supplements/
    python analysis/build_tables_s8_s9_s10.py --out-dir /tmp/check   # dry run elsewhere
    python analysis/build_tables_s8_s9_s10.py --check-only   # assertions only, no output
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- paths
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

OUTPUT_DIR = os.path.join(ROOT, "output")
SUPP_DIR = os.path.join(ROOT, "paper_supplements")

# Intercept of the published closed-form equation.
INTERCEPT = -0.2692300524

# Published Table 3 values for the test set: (R2, MAE, RMSE).
PUBLISHED_TEST = {
    "formula": (0.4861, 0.8272, 0.9955),
    "xgboost": (0.5288, 0.7411, 0.9532),
    "ebm": (0.4617, 0.8259, 1.0188),
}


def _read(name: str) -> pd.DataFrame:
    """Read a CSV from output/ with an explicit, location-independent path."""
    return pd.read_csv(os.path.join(OUTPUT_DIR, name))


def segment_mask(values: pd.Series, range_text: str, train_min: float,
                 train_max: float) -> np.ndarray:
    """Boolean mask selecting the rows of `values` that fall in one S4 segment.

    The S4 `range_readable` column uses four shapes:
        "缺失"                      missing, or outside the training range
        "分类水平 <level>"           categorical level
        "a ≤ x <= b"                closed interval (first segment)
        "a < x <= b"                half-open interval
    """
    text = str(range_text)
    if "缺失" in text:
        return (values.isna() | (values < train_min) | (values > train_max)).values
    if text.startswith("分类水平"):
        level = float(text.split("分类水平")[1].strip())
        return (values == level).values
    if " ≤ x <= " in text:
        lo, hi = text.split(" ≤ x <= ")
        return ((values >= float(lo)) & (values <= float(hi))).values
    lo, hi = text.split(" < x <= ")
    return ((values > float(lo)) & (values <= float(hi))).values


def locate_segment(value: float, ranges: pd.Series, weights: pd.Series):
    """Return (segment label, weight) for a single descriptor value."""
    for range_text, weight in zip(ranges, weights):
        text = str(range_text)
        if "缺失" in text:
            continue
        if text.startswith("分类水平"):
            if value == float(text.split("分类水平")[1].strip()):
                return f"x = {value:g}", weight
        elif " ≤ x <= " in text:
            lo, hi = text.split(" ≤ x <= ")
            if float(lo) <= value <= float(hi):
                return text, weight
        else:
            lo, hi = text.split(" < x <= ")
            if float(lo) < value <= float(hi):
                return text, weight
    return None, None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=SUPP_DIR,
                    help="directory for the three CSV files (default: paper_supplements/)")
    ap.add_argument("--check-only", action="store_true",
                    help="run the assertions without writing any file")
    args = ap.parse_args()

    selected = _read("top10_selected_features.csv")["feature"].tolist()
    test = _read("test_combined.csv")
    train = _read("train_combined.csv")
    s4 = pd.read_csv(os.path.join(SUPP_DIR, "Table_S4_piecewise_weights.csv"))

    pred_formula = _read("top10_formula_test_predictions.csv")
    pred_xgb = _read("top10_xgboost_test_predictions.csv")
    pred_ebm = _read("top10_ebm_test_predictions.csv")

    y_true = test["logBB"].astype(float).values
    assert np.allclose(pred_formula.logBB_true.values, y_true)
    assert np.allclose(pred_xgb.logBB_true.values, y_true)
    assert np.allclose(pred_ebm.logBB_true.values, y_true), "prediction files misaligned with test set"

    # ---------------- Assertion 1: S8 must reproduce Table 3 ----------------
    for key, frame in (("formula", pred_formula), ("xgboost", pred_xgb), ("ebm", pred_ebm)):
        p = frame.logBB_pred.values
        r2 = r2_score(y_true, p)
        mae = mean_absolute_error(y_true, p)
        rmse = float(np.sqrt(mean_squared_error(y_true, p)))
        expected = PUBLISHED_TEST[key]
        assert abs(round(r2, 4) - expected[0]) < 1e-9, f"{key} R2 {r2:.6f} != {expected[0]}"
        assert abs(round(mae, 4) - expected[1]) < 1e-9, f"{key} MAE {mae:.6f} != {expected[1]}"
        assert abs(round(rmse, 4) - expected[2]) < 1e-9, f"{key} RMSE {rmse:.6f} != {expected[2]}"
        print(f"[check 1 OK] {key}: R2={r2:.4f} MAE={mae:.4f} RMSE={rmse:.4f}")

    # ---------------- Table S8 ----------------
    s8 = pd.DataFrame({
        "No.": range(1, len(test) + 1),
        "Compound": test["compound"].astype(str).values,
        "logBB_exp": np.round(y_true, 3),
        "logBB_calc": np.round(pred_formula.logBB_pred.values, 4),
        "Residual": np.round(pred_formula.logBB_pred.values - y_true, 4),
        "logBB_XGB": np.round(pred_xgb.logBB_pred.values, 4),
        "logBB_EBM": np.round(pred_ebm.logBB_pred.values, 4),
    })

    # ---------------- Table S9 ----------------
    columns = {"compound": test["compound"].astype(str).values}
    for descriptor in selected:
        columns[descriptor] = pd.to_numeric(test[descriptor], errors="coerce").values
    s9 = pd.DataFrame(columns)
    missing = {c: int(s9[c].isna().sum()) for c in selected if s9[c].isna().sum()}
    print(f"S9 shape {s9.shape} | descriptors with missing values: {missing or 'none'}")

    # ---------------- Assertion 2: S9 + S4 must reproduce logBB_calc --------
    recomputed = np.full(len(test), INTERCEPT)
    for descriptor in selected:
        subset = s4[s4.descriptor == descriptor]
        values = s9[descriptor]
        train_values = pd.to_numeric(train[descriptor], errors="coerce")
        tmin, tmax = train_values.min(), train_values.max()
        contribution = np.zeros(len(test))
        for _, row in subset.iterrows():
            mask = segment_mask(values, row["range_readable"], tmin, tmax)
            contribution[mask] += row["weight"]
        recomputed += contribution
    deviation = np.abs(recomputed - pred_formula.logBB_pred.values)
    print(f"[check 2] S9 + S4 recomputation vs model prediction: max deviation {deviation.max():.2e}")
    assert deviation.max() < 1e-8, "S9/S4 recomputation failed"

    # ---------------- Table S10: worked example ----------------
    complete = s9[selected].notna().all(axis=1).values
    residual = np.abs(pred_formula.logBB_pred.values - y_true)
    candidates = np.where(complete)[0]
    # a compound with no missing descriptor and a median-sized residual
    pick = int(candidates[np.argsort(residual[candidates])][len(candidates) // 2])
    compound = str(test["compound"].iloc[pick])

    rows = []
    total = INTERCEPT
    for descriptor in selected:
        value = float(s9.loc[pick, descriptor])
        subset = s4[s4.descriptor == descriptor]
        segment, weight = locate_segment(value, subset["range_readable"], subset["weight"])
        assert segment is not None, f"{descriptor}: no matching segment found"
        rows.append({"Descriptor": descriptor, "Value": round(value, 6),
                     "Segment": segment, "Weight w": round(float(weight), 6)})
        total += float(weight)
    s10 = pd.DataFrame(rows)

    print(f"[check 3] worked example -> {compound} (row {pick + 1})")
    print(f"          intercept + sum(w) = {total:.6f} | model prediction "
          f"{pred_formula.logBB_pred.values[pick]:.6f} | observed {y_true[pick]:.3f} | "
          f"residual {pred_formula.logBB_pred.values[pick] - y_true[pick]:+.4f}")
    assert abs(total - pred_formula.logBB_pred.values[pick]) < 1e-6, \
        "worked example sum does not match the prediction"
    print(s10.to_string(index=False))

    # ---------------- write ----------------
    if args.check_only:
        print("\n--check-only: no files written")
        return 0

    os.makedirs(args.out_dir, exist_ok=True)
    for table, name in ((s8, "Table_S8_predictions.csv"),
                        (s9, "Table_S9_descriptor_values.csv"),
                        (s10, "Table_S10_worked_example.csv")):
        table.to_csv(os.path.join(args.out_dir, name), index=False, encoding="utf-8-sig")
        print(f"written -> {os.path.join(args.out_dir, name)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
