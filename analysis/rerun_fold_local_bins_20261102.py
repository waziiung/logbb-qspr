# -*- coding: utf-8 -*-
"""独立重跑：每个交叉验证训练折单独拟合分箱边界。

旧版结果保留在 output/ 及 paper_supplements/；本脚本所有结果写入
output/fold_local_bins_20261102/，不覆盖旧文件。
"""
import os, sys, json, shutil, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold as _KF
import xgboost as xgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from top10_pipeline import ALPHAS, MI10, LIT_PREFIX
from config import XGB_PARAMS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output", "fold_local_bins_20261102")
os.makedirs(OUT, exist_ok=True)

def make_design_from_fit(df_fit, df_apply, feat):
    s = pd.to_numeric(df_fit[feat], errors="coerce")
    vals = s.dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        qs = np.array([0.0, 1.0])
    else:
        nb = min(12, max(4, max(1, len(np.unique(vals)) // 10)))
        qs = np.unique(np.quantile(vals, np.linspace(0, 1, nb + 1)))
        if len(qs) < 3:
            qs = np.array([vals.min(), vals.max()])
        if qs[0] == qs[-1]:
            qs = np.array([qs[0] - 0.5, qs[0] + 0.5])
    nseg = len(qs) - 1
    cut = pd.cut(pd.to_numeric(df_apply[feat], errors="coerce"), bins=qs,
                 labels=False, include_lowest=True, duplicates="drop")
    cut = cut.fillna(nseg).astype(int).reset_index(drop=True)
    D = pd.concat([(cut == b).astype(float) for b in range(nseg + 1)], axis=1)
    D.columns = [f"{feat}__bin{b}" for b in range(nseg)] + [f"{feat}__NaN"]
    return D

def design(df_fit, df_apply, feats):
    return pd.concat([make_design_from_fit(df_fit, df_apply, f) for f in feats], axis=1)

def score_formula_fold(df_fit, y_fit, df_apply, y_apply, feats):
    m = RidgeCV(alphas=ALPHAS).fit(design(df_fit, df_fit, feats).values, y_fit)
    return r2_score(y_apply, m.predict(design(df_fit, df_apply, feats).values))

def forward_select_fold_local(train, y, cands, n_splits=5, seed=42, max_feat=10):
    selected, rem = [], list(cands)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(kf.split(train))
    trace = []
    while len(selected) < max_feat and rem:
        best, best_cv = None, -1e99
        for c in rem:
            rawset = selected + [c]
            vals = train[rawset].apply(pd.to_numeric, errors="coerce")
            med = vals.median(); Xv = vals.fillna(med).to_numpy()
            # Keep the same operational VIF guard as the original pipeline.
            from top10_pipeline import max_vif
            if np.isnan(Xv).any() or max_vif(Xv) > 10:
                continue
            fold_scores = []
            for i_tr, i_va in splits:
                df_tr = train.iloc[i_tr].reset_index(drop=True)
                df_va = train.iloc[i_va].reset_index(drop=True)
                yy_tr, yy_va = y[i_tr], y[i_va]
                fold_scores.append(score_formula_fold(df_tr, yy_tr, df_va, yy_va, rawset))
            cvmean = float(np.mean(fold_scores))
            if cvmean > best_cv:
                best_cv, best = cvmean, c
        if best is None:
            break
        selected.append(best); rem.remove(best)
        trace.append({"step": len(selected), "selected": best, "cv_r2_mean": best_cv})
    return selected, trace

def metrics(y, p):
    return {"R2": float(r2_score(y, p)), "MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p)))}

def fit_predict_models(train, y, apply, feats):
    Dtr, Da = design(train, train, feats), design(train, apply, feats)
    fm = RidgeCV(alphas=ALPHAS).fit(Dtr.values, y)
    result = {"formula": fm.predict(Da.values)}
    xm = xgb.XGBRegressor(**XGB_PARAMS).fit(train[feats].apply(pd.to_numeric, errors="coerce"), y)
    result["xgboost"] = xm.predict(apply[feats].apply(pd.to_numeric, errors="coerce"))
    try:
        from interpret.glassbox import ExplainableBoostingRegressor
        em = ExplainableBoostingRegressor(feature_names=feats, interactions=10, max_rounds=2000,
            learning_rate=0.01, random_state=42, min_samples_leaf=5, outer_bags=8).fit(
                train[feats], y)
        result["ebm"] = em.predict(apply[feats])
    except Exception as e:
        with open(os.path.join(OUT, "ebm_unavailable.txt"), "w", encoding="utf-8") as fh:
            fh.write(repr(e))
    return result

def main():
    tr = pd.read_csv(os.path.join(ROOT, "output", "train_combined.csv"))
    va = pd.read_csv(os.path.join(ROOT, "output", "val_combined.csv"))
    te = pd.read_csv(os.path.join(ROOT, "output", "test_combined.csv"))
    y = tr.logBB.to_numpy(float); yva = va.logBB.to_numpy(float); yte = te.logBB.to_numpy(float)
    lit = [c for c in tr.columns if c.startswith(LIT_PREFIX)]
    cands = lit + [c for c in MI10 if c in tr.columns]
    pd.DataFrame({"candidate": cands}).to_csv(os.path.join(OUT, "candidate_pool.csv"), index=False)

    selected, trace = forward_select_fold_local(tr, y, cands)
    pd.DataFrame(trace).to_csv(os.path.join(OUT, "selection_trace_fold_local.csv"), index=False)
    with open(os.path.join(OUT, "selected_features.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(selected))

    preds_va = fit_predict_models(tr, y, va, selected)
    preds_te = fit_predict_models(tr, y, te, selected)
    rows = []
    for name, p in preds_va.items():
        rows.append({"model": name, "set": "validation", "n": len(yva), **metrics(yva, p)})
    for name, p in preds_te.items():
        rows.append({"model": name, "set": "test", "n": len(yte), **metrics(yte, p)})
        pd.DataFrame({"logBB_true": yte, "logBB_pred": p}).to_csv(os.path.join(OUT, f"{name}_test_predictions.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "performance_validation_test.csv"), index=False)

    # Outer CV: every outer training fold and every inner training fold gets its own bins.
    outer = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_rows = []
    for fold, (ii, oo) in enumerate(outer.split(tr)):
        dfi, dfo = tr.iloc[ii].reset_index(drop=True), tr.iloc[oo].reset_index(drop=True)
        yi, yo = y[ii], y[oo]
        sel, _ = forward_select_fold_local(dfi, yi, cands, seed=42 + fold)
        pp = fit_predict_models(dfi, yi, dfo, sel)
        for name, p in pp.items():
            cv_rows.append({"fold": fold, "model": name, "n_features": len(sel), "selected": ",".join(sel), "R2": r2_score(yo, p)})
        print(f"outer fold {fold}: {sel}", flush=True)
    cdf = pd.DataFrame(cv_rows); cdf.to_csv(os.path.join(OUT, "conditional_nested_cv_fold_local.csv"), index=False)
    summary = cdf.groupby("model").R2.agg(["mean", "std"]).reset_index()
    summary.to_csv(os.path.join(OUT, "conditional_nested_cv_summary.csv"), index=False)
    with open(os.path.join(OUT, "run_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"description": "fold-local bin boundaries; old output untouched", "selected": selected,
                   "n_candidates": len(cands), "train_val_test": [len(tr), len(va), len(te)]}, fh, ensure_ascii=False, indent=2)
    print("selected:", selected)
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
