# -*- coding: utf-8 -*-
"""Re-run the XGBoost row of Table 3 and compare it with the published value.

XGBoost is the only reported result that is materially sensitive to the library
version: the published numbers were produced with xgboost 3.4.0 on Python
3.13.14, and re-running the same code under xgboost 3.2.0 yields
R2 = 0.5019 instead of 0.5288 (a difference of 0.027). This script exists so
that the sensitivity is reproducible rather than anecdotal.

It reproduces lines 217-233 of top10_pipeline.py without recomputing any
descriptor: the final ten descriptors are read from
output/top10_selected_features.csv and the split from output/*_combined.csv.

Usage
-----
    python analysis/verify_xgb_version_sensitivity.py

Exit code 0 if the published numbers are reproduced, 1 otherwise (a mismatch is
expected on environments that do not match requirements_fixed.txt).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import XGB_PARAMS  # noqa: E402

# Published Table 3 values for XGBoost on the test set: (R2, MAE, RMSE).
PUBLISHED = (0.5288, 0.7411, 0.9532)


def main() -> int:
    selected = pd.read_csv(
        os.path.join(ROOT, "output", "top10_selected_features.csv"))["feature"].tolist()
    train = pd.read_csv(os.path.join(ROOT, "output", "train_combined.csv"))
    test = pd.read_csv(os.path.join(ROOT, "output", "test_combined.csv"))

    # identical to top10_pipeline.py: numeric coercion only, NaNs are kept
    # because XGBoost handles missing values natively
    Xtr = train[selected].apply(pd.to_numeric, errors="coerce")
    Xte = test[selected].apply(pd.to_numeric, errors="coerce")
    ytr = train["logBB"].astype(float).values
    yte = test["logBB"].astype(float).values

    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)

    r2 = r2_score(yte, pred)
    mae = mean_absolute_error(yte, pred)
    rmse = float(np.sqrt(mean_squared_error(yte, pred)))

    print(f"environment : python {sys.version.split()[0]}, xgboost {xgb.__version__}")
    print(f"recomputed  : R2={r2:.4f}  MAE={mae:.4f}  RMSE={rmse:.4f}")
    print(f"published   : R2={PUBLISHED[0]}  MAE={PUBLISHED[1]}  RMSE={PUBLISHED[2]}")

    ok = (abs(round(r2, 4) - PUBLISHED[0]) < 1e-9
          and abs(round(mae, 4) - PUBLISHED[1]) < 1e-9
          and abs(round(rmse, 4) - PUBLISHED[2]) < 1e-9)
    if ok:
        print("MATCH - this environment reproduces Table 3")
    else:
        print(f"MISMATCH - R2 differs by {r2 - PUBLISHED[0]:+.4f}. "
              f"See 'Known limitations' in README.md; use the environment in "
              f"requirements_fixed.txt to reproduce the published XGBoost row.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
