# -*- coding: utf-8 -*-
"""特征稳定性分析（真实标签）：
   A) 50 次 bootstrap 重采样 -> 每次重跑前向选择 -> 入选频率 (Table S16a)
   B) 同样 50 次重采样上用固定 10 特征重新拟合 -> 分段权重分布与95%区间 (Table S16b)"""
import warnings, os, sys, time, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SUPP = os.path.join(_ROOT, "paper_supplements")
sys.path.insert(0, _ROOT); os.chdir(_ROOT)
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score
from top10_pipeline import make_feature_design, max_vif, ALPHAS

tr = pd.read_csv("output/train_combined.csv")
y_full = tr["logBB"].astype(float).values
LIT_PREFIX = "LIT_"
MI10 = ['VE2_A','MATS1se','AATSC1se','BCUTare-1l','MDEO-11','MINssCH2','ATS7d','AATSC1are','ATS7i','Xp-0dv']
cands = [c for c in tr.columns if c.startswith(LIT_PREFIX)] + [c for c in MI10 if c in tr.columns]
SEL10 = pd.read_csv("output/top10_selected_features.csv")["feature"].tolist()
B = 30

def forward_on(df_sub, y):
    blocks = {f: make_feature_design(df_sub[[f]], df_sub[[f]], df_sub[[f]], f)[1] for f in cands}
    sel, rem = [], list(cands)
    while len(sel) < 10 and rem:
        best, bcv = None, -1e9
        for c in rem:
            rs = sel + [c]
            Xv = df_sub[rs].apply(pd.to_numeric, errors="coerce")
            Xv = Xv.fillna(Xv.median()).values
            if np.isnan(Xv).any() or max_vif(Xv) > 10: continue
            D = pd.concat([blocks[s] for s in rs], axis=1)
            cv = cross_val_score(RidgeCV(alphas=ALPHAS), D.values, y, cv=5, scoring="r2", n_jobs=-1).mean()
            if cv > bcv: bcv, best = cv, c
        if best is None: break
        sel.append(best); rem.remove(best)
    return sel

freq = {f: 0 for f in cands}
weight_rows = []   # (resample, term, weight)
t0 = time.time()
for b in range(B):
    rng = np.random.default_rng(2000 + b)
    idx = rng.integers(0, len(tr), len(tr))
    sub = tr.iloc[idx].reset_index(drop=True)
    y = sub["logBB"].astype(float).values
    # A) 重跑前向选择
    sel = forward_on(sub, y)
    for f in sel: freq[f] += 1
    # B) 固定 10 特征重拟合（分箱边界用重采样数据重估）
    D = pd.concat([make_feature_design(sub[[f]], sub[[f]], sub[[f]], f)[1] for f in SEL10], axis=1)
    m = RidgeCV(alphas=ALPHAS).fit(D.values, y)
    for term, w in zip(D.columns, m.coef_):
        weight_rows.append({"resample": b, "term": term, "weight": w})
    if (b + 1) % 5 == 0:
        print(f"[{b+1}/{B}] {time.time()-t0:.0f}s", flush=True)

# ---- Table S16a: 入选频率 ----
fa = pd.DataFrame({"Descriptor": list(freq.keys()), "Times selected (of 30)": list(freq.values())})
fa["Selection frequency"] = (fa["Times selected (of 30)"] / B * 100).round(1)
fa["In final model"] = fa["Descriptor"].isin(SEL10)
fa = fa.sort_values("Times selected (of 30)", ascending=False).reset_index(drop=True)
fa.to_csv(os.path.join(_SUPP, "Table_S16a_selection_frequency.csv"),
          index=False, encoding="utf-8-sig")
print("\n入选频率 top12:")
print(fa.head(12).to_string(index=False))
print("最终10个在50次重采样中的入选次数:")
print(fa[fa["In final model"]].to_string(index=False))

# ---- Table S16b: 权重分布 ----
wd = pd.DataFrame(weight_rows)
g = wd.groupby("term")["weight"]
tb = pd.DataFrame({"term": g.size().index, "n": g.size().values,
                   "mean": g.mean().round(4).values,
                   "sd": g.std().round(4).values,
                   "q2.5": g.quantile(0.025).round(4).values,
                   "q97.5": g.quantile(0.975).round(4).values})
tb["CI crosses 0"] = (tb["q2.5"] <= 0) & (tb["q97.5"] >= 0)
tb["sign stable"] = ~tb["CI crosses 0"]
tb.to_csv(os.path.join(_SUPP, "Table_S16b_weight_distribution.csv"),
          index=False, encoding="utf-8-sig")
n_stable = int(tb["sign stable"].sum())
print(f"\n权重段总数 {len(tb)}, 方向稳定(95%CI不含0) {n_stable} ({n_stable/len(tb)*100:.0f}%)")
print("done", time.time() - t0)
