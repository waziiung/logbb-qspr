import warnings, os, sys
warnings.filterwarnings("ignore")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SUPP = os.path.join(_ROOT, "paper_supplements")
sys.path.insert(0, _ROOT); os.chdir(_ROOT)
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from top10_pipeline import make_feature_design, ALPHAS, decide_mode

sel = pd.read_csv("output/top10_selected_features.csv")["feature"].tolist()
tr = pd.read_csv("output/train_combined.csv")
y = tr["logBB"].astype(float).values

Dtr = None
structs = {}
for f in sel:
    cn, btr, _, _, st = make_feature_design(tr[[f]], tr[[f]], tr[[f]], f)
    structs[f] = (cn, st)
    Dtr = btr if Dtr is None else pd.concat([Dtr, btr], axis=1)

m = RidgeCV(alphas=ALPHAS).fit(Dtr.values, y)
coef = dict(zip(Dtr.columns, m.coef_))
print(f"截距 = {m.intercept_:.10f}   alpha = {m.alpha_:.6g}")
print(f"列数 = {Dtr.shape[1]}")

rows = []
for f in sel:
    cn, st = structs[f]
    mode = "categorical" if st[0][1] == "categorical" else "continuous"
    v = pd.to_numeric(tr[f], errors="coerce")
    if mode == "continuous":
        edges = [s[2] for s in st[:-1]] + [st[-2][3]]
    for i, (nm, md, lo, hi) in enumerate(st):
        w = coef[nm]
        if md == "categorical":
            rng = "missing" if lo == "NaN" else f"= {lo}"
            desc = "缺失值" if lo == "NaN" else f"分类水平 {lo}"
        else:
            if lo == "NaN":
                rng = "missing_or_out_of_range"
                desc = "缺失 或 超出训练范围"
            else:
                closed_left = abs(float(lo) - float(v.min())) < 1e-12  # pd.cut include_lowest=True
                op = " ≤ " if closed_left else " < "
                rng = f"{'[' if closed_left else '('}{lo!r}, {hi!r}]"
                desc = f"{lo!r}{op}x <= {hi!r}"
        rows.append({"descriptor": f, "term": nm, "type": mode, "range": rng,
                     "range_readable": desc, "weight": round(float(w), 10)})
out = pd.DataFrame(rows)
out.to_csv(os.path.join(_SUPP, "Table_S4_piecewise_weights.csv"), index=False, encoding="utf-8-sig")
print("总行数:", len(out), " (每个描述符段数+缺失项)")
print(out.groupby("descriptor").size().to_string())

# 用全精度表回算测试集，验证可复现
te = pd.read_csv("output/test_combined.csv")
Dte = None
for f in sel:
    cn, _, _, bte, _ = make_feature_design(tr[[f]], tr[[f]], te[[f]], f)
    Dte = bte if Dte is None else pd.concat([Dte, bte], axis=1)
p = m.intercept_ + Dte.values @ m.coef_
print("全精度表(截距+各段权重)回算测试集: 最大偏差 = %.2e" % np.abs(p - m.predict(Dte.values)).max())
