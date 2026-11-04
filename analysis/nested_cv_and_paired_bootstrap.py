# -*- coding: utf-8 -*-
"""1) 嵌套 CV（每折只做一次前向选择，三模型复用）
   2) 配对 bootstrap：测试集上三模型 R² 差异的 95% 区间
"""
import warnings, os, sys
warnings.filterwarnings("ignore")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SUPP = os.path.join(_ROOT, "paper_supplements")
sys.path.insert(0, _ROOT); os.chdir(_ROOT)
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
import xgboost as xgb

from top10_pipeline import make_feature_design, forward_select, ALPHAS
from config import XGB_PARAMS

OUT_DIR = _SUPP
tr = pd.read_csv("output/train_combined.csv")
ytr = tr["logBB"].astype(float).values
LIT = [c for c in tr.columns if c.startswith("LIT_")]
MI10 = ['VE2_A', 'MATS1se', 'AATSC1se', 'BCUTare-1l', 'MDEO-11',
        'MINssCH2', 'ATS7d', 'AATSC1are', 'ATS7i', 'Xp-0dv']
CANDS = LIT + [c for c in MI10 if c in tr.columns]
FINAL10 = pd.read_csv("output/top10_selected_features.csv")["feature"].tolist()
print(f"候选 {len(CANDS)}，最终特征 {len(FINAL10)}", flush=True)


def design(df_fit, df_apply, feats):
    return pd.concat([make_feature_design(df_fit[[f]], df_fit[[f]], df_apply[[f]], f)[3] for f in feats], axis=1)


def fit_pred(train_df, y_tr, apply_df, feats, model):
    if model == "formula":
        m = RidgeCV(alphas=ALPHAS).fit(design(train_df, train_df, feats).values, y_tr)
        return m.predict(design(train_df, apply_df, feats).values)
    Xtr = train_df[feats].apply(pd.to_numeric, errors="coerce")
    Xap = apply_df[feats].apply(pd.to_numeric, errors="coerce")
    if model == "xgboost":
        return xgb.XGBRegressor(**XGB_PARAMS).fit(Xtr, y_tr).predict(Xap)
    from interpret.glassbox import ExplainableBoostingRegressor
    m = ExplainableBoostingRegressor(feature_names=feats, interactions=10, max_rounds=2000,
                                     learning_rate=0.01, random_state=42, min_samples_leaf=5,
                                     outer_bags=8).fit(Xtr, y_tr)
    return m.predict(Xap)


kf = KFold(n_splits=5, shuffle=True, random_state=42)
folds = list(kf.split(tr))
acc = {m: {"nested": [], "fixed": []} for m in ["formula", "xgboost", "ebm"]}
sels = []

for k, (i_in, i_out) in enumerate(folds):
    df_in = tr.iloc[i_in].reset_index(drop=True)
    df_out = tr.iloc[i_out].reset_index(drop=True)
    y_in, y_out = ytr[i_in], ytr[i_out]
    blocks = {c: make_feature_design(df_in[[c]], df_in[[c]], df_in[[c]], c)[1] for c in CANDS}
    sel = forward_select(df_in, y_in, CANDS, blocks, 10)
    sels.append(",".join(sel))
    print(f"[fold{k}] 选中({len(sel)}): {sel}", flush=True)
    for model in acc:
        r2_n = r2_score(y_out, fit_pred(df_in, y_in, df_out, sel, model))
        r2_f = r2_score(y_out, fit_pred(df_in, y_in, df_out, FINAL10, model))
        acc[model]["nested"].append(r2_n); acc[model]["fixed"].append(r2_f)
        print(f"    {model:<8s} nested={r2_n:.4f}  fixed={r2_f:.4f}", flush=True)

rows = []
for m, d in acc.items():
    rows.append({"model": m,
                 "nested_mean": round(float(np.mean(d["nested"])), 4),
                 "nested_sd": round(float(np.std(d["nested"])), 4),
                 "fixed_mean": round(float(np.mean(d["fixed"])), 4),
                 "fixed_sd": round(float(np.std(d["fixed"])), 4),
                 "selection_bias": round(float(np.mean(d["fixed"]) - np.mean(d["nested"])), 4),
                 "nested_folds": [round(x, 4) for x in d["nested"]],
                 "fixed_folds": [round(x, 4) for x in d["fixed"]]})
res = pd.DataFrame(rows)
res["per_fold_selection"] = "|".join(sels)
res.to_csv(os.path.join(OUT_DIR, "nested_cv_results.csv"), index=False, encoding="utf-8-sig")
print("\n=== 嵌套 CV 汇总 ===")
for r in rows:
    print(f"  {r['model']:<8s} nested={r['nested_mean']:.4f}±{r['nested_sd']:.4f}  "
          f"fixed={r['fixed_mean']:.4f}±{r['fixed_sd']:.4f}  bias={r['selection_bias']:+.4f}")

# ---------------- 配对 bootstrap ----------------
te = pd.read_csv("output/test_combined.csv"); yte = te["logBB"].astype(float).values
preds = {}
for k, f in [("formula", "top10_formula_test_predictions.csv"),
             ("xgboost", "top10_xgboost_test_predictions.csv"),
             ("ebm", "top10_ebm_test_predictions.csv")]:
    preds[k] = pd.read_csv("output/" + f)["logBB_pred"].values

rng = np.random.default_rng(2026)
B, n = 5000, len(yte)
boot = {k: [] for k in preds}
for _ in range(B):
    idx = rng.integers(0, n, n)
    for k, p in preds.items():
        boot[k].append(r2_score(yte[idx], p[idx]))
boot = {k: np.array(v) for k, v in boot.items()}

bs_rows = []
for k in preds:
    lo, hi = np.percentile(boot[k], [2.5, 97.5])
    bs_rows.append({"type": "single", "model": k, "mean": round(float(boot[k].mean()), 4),
                    "low": round(float(lo), 4), "high": round(float(hi), 4)})
for a, b in [("xgboost", "formula"), ("xgboost", "ebm"), ("formula", "ebm")]:
    d = boot[a] - boot[b]
    lo, hi = np.percentile(d, [2.5, 97.5])
    bs_rows.append({"type": f"{a}-{b}", "model": "", "mean": round(float(d.mean()), 4),
                    "low": round(float(lo), 4), "high": round(float(hi), 4),
                    "crosses_zero": bool(lo < 0 < hi)})
pd.DataFrame(bs_rows).to_csv(os.path.join(OUT_DIR, "paired_bootstrap_test.csv"), index=False, encoding="utf-8-sig")
print("\n=== 配对 Bootstrap (B=5000, test n=86) ===")
for r in bs_rows:
    print(f"  {r['type']:<16s} {r.get('model',''):<8s} mean={r['mean']:+.4f} "
          f"95%CI=[{r['low']:+.4f},{r['high']:+.4f}]" + ("  跨0→不显著" if r.get("crosses_zero") else ""))
print("\n完成")
