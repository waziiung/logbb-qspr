# -*- coding: utf-8 -*-
"""全管线 Y-randomization：置换标签 -> 重跑前向选择 -> 重新拟合 -> 原始测试集评估
   B=50, seeds 1000..1049; 输出 Table_S15_full_pipeline_yrandom.csv"""
import warnings, os, sys, time, json, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SUPP = os.path.join(_ROOT, "paper_supplements")
sys.path.insert(0, _ROOT); os.chdir(_ROOT)
import xgboost as xgb
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from top10_pipeline import make_feature_design, max_vif, ALPHAS
from config import XGB_PARAMS

tr = pd.read_csv("output/train_combined.csv")
te = pd.read_csv("output/test_combined.csv")
ytr = tr["logBB"].astype(float).values
yte = te["logBB"].astype(float).values
LIT_PREFIX = "LIT_"
MI10 = ['VE2_A','MATS1se','AATSC1se','BCUTare-1l','MDEO-11','MINssCH2','ATS7d','AATSC1are','ATS7i','Xp-0dv']
cands = [c for c in tr.columns if c.startswith(LIT_PREFIX)] + [c for c in MI10 if c in tr.columns]
blocks = {f: make_feature_design(tr[[f]], tr[[f]], tr[[f]], f)[1] for f in cands}   # 分箱与标签无关, 预计算
Xtr_raw = tr[cands].apply(pd.to_numeric, errors="coerce")
Xte_raw = te[cands].apply(pd.to_numeric, errors="coerce")

R2_OBS = {"formula": 0.4861, "xgboost": 0.5288}
B = 50

def cross_val_score_est(D, y, k=5):
    from sklearn.model_selection import cross_val_score
    return cross_val_score(RidgeCV(alphas=ALPHAS), D, y, cv=k, scoring="r2").mean()

rows = []
t0 = time.time()
for b in range(B):
    rng = np.random.default_rng(1000 + b)
    yp = rng.permutation(ytr)
    # -- 前向选择(置换标签) --
    sel, rem = [], list(cands)
    while len(sel) < 10 and rem:
        best, bcv = None, -1e9
        for c in rem:
            rs = sel + [c]
            Xv = Xtr_raw[rs].fillna(Xtr_raw[rs].median()).values
            if np.isnan(Xv).any() or max_vif(Xv) > 10: continue
            D = pd.concat([blocks[s] for s in rs], axis=1)
            cv = cross_val_score_est(D.values, yp)
            if cv > bcv: bcv, best = cv, c
        if best is None: break
        sel.append(best); rem.remove(best)
    # -- 重新拟合(置换标签) 并在原始测试集评估(真实测试标签) --
    Dtr = pd.concat([blocks[s] for s in sel], axis=1)
    Dte = pd.concat([make_feature_design(tr[[f]], tr[[f]], te[[f]], f)[3] for f in sel], axis=1)
    m = RidgeCV(alphas=ALPHAS).fit(Dtr.values, yp)
    r2_f = r2_score(yte, m.predict(Dte.values))
    mx = xgb.XGBRegressor(**XGB_PARAMS).fit(Xtr_raw[sel].values, yp)
    r2_x = r2_score(yte, mx.predict(Xte_raw[sel].values))
    rows.append({"perm": b, "seed": 1000 + b, "R2_formula": round(r2_f, 4),
                 "R2_xgboost": round(r2_x, 4), "n_selected": len(sel),
                 "selected": ";".join(sel)})
    print(f"[{b+1}/{B}] formula={r2_f:.4f} xgb={r2_x:.4f}  ({time.time()-t0:.0f}s)", flush=True)

df = pd.DataFrame(rows)
def summ(col, obs):
    v = df[col].values
    p = (1 + int((v >= obs).sum())) / (1 + B)
    return {"model": col.replace("R2_", ""), "B": B, "mean": round(v.mean(), 4),
            "sd": round(v.std(), 4), "max": round(v.max(), 4),
            "R2_observed": obs, "empirical_p": round(p, 4)}
summary = [summ("R2_formula", 0.4861), summ("R2_xgboost", 0.5288)]
print(json.dumps(summary, indent=1))
df.to_csv(os.path.join(_SUPP, "Table_S15_full_pipeline_yrandom.csv"),
          index=False, encoding="utf-8-sig")
pd.DataFrame(summary).to_csv(os.path.join(_SUPP, "Table_S15_summary.csv"),
                             index=False, encoding="utf-8-sig")
print("done", time.time() - t0)
