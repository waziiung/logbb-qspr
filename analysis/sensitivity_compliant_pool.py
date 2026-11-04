# -*- coding: utf-8 -*-
"""敏感性分析：改用论文所述"完全合规"的候选池（31 个 VIF 后数据驱动候选 + 54 文献描述符）
重新做前向选择，比较与主模型（54 LIT + MI10 硬编码池）的性能差异。
"""
import warnings, os, sys
warnings.filterwarnings("ignore")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SUPP = os.path.join(_ROOT, "paper_supplements")
sys.path.insert(0, _ROOT); os.chdir(_ROOT)
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import cross_val_score

from top10_pipeline import make_feature_design, forward_select, ALPHAS
from config import XGB_PARAMS
import xgboost as xgb

OUT = "output"
tr = pd.read_csv(f"{OUT}/train_combined.csv")
va = pd.read_csv(f"{OUT}/val_combined.csv")
te = pd.read_csv(f"{OUT}/test_combined.csv")
ytr, yva, yte = [d["logBB"].astype(float).values for d in (tr, va, te)]

lit = [c for c in tr.columns if c.startswith("LIT_")]

# ---- 重建论文所述的 31 个 VIF 后候选 ----
mi = pd.read_csv(f"{OUT}/mi_ranking.csv"); sh = pd.read_csv(f"{OUT}/shap_ranking.csv")
u = list(dict.fromkeys(mi.head(20)["feature"].tolist() + sh.head(30)["feature"].tolist()))
X = tr[u].apply(pd.to_numeric, errors="coerce"); X = X.fillna(X.median()).values
feats, removed = list(u), []
while len(feats) > 1:
    bi, bv = -1, 0.0
    for i in range(len(feats)):
        y = X[:, i]; Xo = np.delete(X, i, axis=1)
        r2 = LinearRegression().fit(Xo, y).score(Xo, y)
        v = 1 / (1 - r2) if r2 < 1 else 1e6
        if v > bv:
            bi, bv = i, v
    if bv <= 10:
        break
    removed.append(feats[bi]); feats.pop(bi); X = np.delete(X, bi, axis=1)
print(f"[合规池] MI20∪SHAP30 = {len(u)} -> VIF>10 剔除 {len(removed)} -> 保留 {len(feats)}", flush=True)

cands = lit + feats
print(f"[合规池] 候选总数 = {len(cands)} ({len(lit)} 文献 + {len(feats)} 数据驱动)", flush=True)

blocks = {c: make_feature_design(tr[[c]], va[[c]], te[[c]], c)[1] for c in cands}
sel = forward_select(tr, ytr, cands, blocks, 10)
print(f"[合规池] 入选 {len(sel)}: {sel}", flush=True)

# ---- 三路模型 ----
Dtr = Dva = Dte = None
for f in sel:
    _, btr, bva, bte, _ = make_feature_design(tr[[f]], va[[f]], te[[f]], f)
    Dtr = btr if Dtr is None else pd.concat([Dtr, btr], axis=1)
    Dva = bva if Dva is None else pd.concat([Dva, bva], axis=1)
    Dte = bte if Dte is None else pd.concat([Dte, bte], axis=1)
m = RidgeCV(alphas=ALPHAS).fit(Dtr.values, ytr)
rows = []
for nm, Dd, yy in [("Train", Dtr, ytr), ("Validation", Dva, yva), ("Test", Dte, yte)]:
    p = m.predict(Dd.values)
    rows.append({"pool": "compliant", "model": "formula", "split": nm,
                 "R2": round(r2_score(yy, p), 4), "MAE": round(mean_absolute_error(yy, p), 4),
                 "RMSE": round(np.sqrt(mean_squared_error(yy, p)), 4)})
cv = cross_val_score(m, Dtr.values, ytr, cv=5, scoring="r2")
print(f"[合规池] formula: CV5={cv.mean():.4f}±{cv.std():.3f}", flush=True)

Xs = lambda d: d[sel].apply(pd.to_numeric, errors="coerce")
xm = xgb.XGBRegressor(**XGB_PARAMS).fit(Xs(tr), ytr)
for nm, d, yy in [("Train", tr, ytr), ("Validation", va, yva), ("Test", te, yte)]:
    p = xm.predict(Xs(d))
    rows.append({"pool": "compliant", "model": "xgboost", "split": nm,
                 "R2": round(r2_score(yy, p), 4), "MAE": round(mean_absolute_error(yy, p), 4),
                 "RMSE": round(np.sqrt(mean_squared_error(yy, p)), 4)})
cvx = cross_val_score(xgb.XGBRegressor(**XGB_PARAMS), Xs(tr), ytr, cv=5, scoring="r2")
print(f"[合规池] xgboost: CV5={cvx.mean():.4f}±{cvx.std():.3f}", flush=True)

from interpret.glassbox import ExplainableBoostingRegressor
em = ExplainableBoostingRegressor(feature_names=sel, interactions=10, max_rounds=2000,
                                  learning_rate=0.01, random_state=42, min_samples_leaf=5,
                                  outer_bags=8).fit(Xs(tr), ytr)
for nm, d, yy in [("Train", tr, ytr), ("Validation", va, yva), ("Test", te, yte)]:
    p = em.predict(Xs(d))
    rows.append({"pool": "compliant", "model": "ebm", "split": nm,
                 "R2": round(r2_score(yy, p), 4), "MAE": round(mean_absolute_error(yy, p), 4),
                 "RMSE": round(np.sqrt(mean_squared_error(yy, p)), 4)})

df = pd.DataFrame(rows)
df.to_csv(os.path.join(_SUPP, "sensitivity_compliant_pool.csv"), index=False, encoding="utf-8-sig")
print(df.to_string(index=False))
print("合规池特征:", ", ".join(sel))
print(f"与主模型重叠: {sorted(set(sel) & set(pd.read_csv('output/top10_selected_features.csv')['feature']))}")
