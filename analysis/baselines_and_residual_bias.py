# -*- coding: utf-8 -*-
"""9.1 基线模型 + 9.2 系统性偏差分析"""
import warnings, os, sys, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SUPP = os.path.join(_ROOT, "paper_supplements")
sys.path.insert(0, _ROOT); os.chdir(_ROOT)
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import spearmanr

OUT = _SUPP
SEL = pd.read_csv("output/top10_selected_features.csv")["feature"].tolist()
def load(n):
    d = pd.read_csv(f"output/{n}_combined.csv")
    return d, d[SEL].apply(pd.to_numeric, errors="coerce"), d["logBB"].astype(float).values
tr, Xtr, ytr = load("train"); va, Xva, yva = load("val"); te, Xte, yte = load("test")
med = Xtr.median()
Xtr_f, Xva_f, Xte_f = Xtr.fillna(med).values, Xva.fillna(med).values, Xte.fillna(med).values

# ---------- 9.1 基线 ----------
rows = []
for name, m in [("OLS (raw 10 descriptors)", LinearRegression()),
                ("Ridge (raw 10 descriptors, RidgeCV)", RidgeCV(alphas=np.logspace(-3, 3, 50)))]:
    m.fit(Xtr_f, ytr)
    for split, X, y in [("Train", Xtr_f, ytr), ("Validation", Xva_f, yva), ("Test", Xte_f, yte)]:
        pr = m.predict(X)
        rows.append({"model": name, "split": split, "n": len(y),
                     "R2": round(r2_score(y, pr), 4),
                     "MAE": round(mean_absolute_error(y, pr), 4),
                     "RMSE": round(np.sqrt(mean_squared_error(y, pr)), 4),
                     "CV5": round(cross_val := __import__("sklearn.model_selection", fromlist=["cross_val_score"])
                                  and 0, 4) if False else ""})
import sklearn.model_selection as sms
cv_ols = sms.cross_val_score(LinearRegression(), Xtr_f, ytr, cv=5, scoring="r2")
cv_ridge = sms.cross_val_score(RidgeCV(alphas=np.logspace(-3, 3, 50)), Xtr_f, ytr, cv=5, scoring="r2")
df = pd.DataFrame(rows)
df["CV5"] = df.apply(lambda r: f"{cv_ols.mean():.4f}±{cv_ols.std():.3f}" if r["model"].startswith("OLS") and r["split"]=="Train"
                     else (f"{cv_ridge.mean():.4f}±{cv_ridge.std():.3f}" if r["model"].startswith("Ridge") and r["split"]=="Train" else "-"), axis=1)
df.to_csv(f"{OUT}/Table_S17_baselines.csv", index=False, encoding="utf-8-sig")
print("=== 9.1 基线（原始10描述符，中位数填补）===")
print(df.to_string(index=False))
print("参考: 加性公式 Test R²=0.4861/RMSE=0.9955/MAE=0.8272; XGB 0.5288/0.9532/0.7411")

# ---------- 9.2 系统性偏差 ----------
print("\n=== 9.2 残差系统性检查（测试集 n=86）===")
res_rows = []
for name, f in [("formula", "top10_formula_test_predictions.csv"),
                ("xgboost", "top10_xgboost_test_predictions.csv"),
                ("ebm", "top10_ebm_test_predictions.csv")]:
    pr = pd.read_csv("output/" + f)["logBB_pred"].values
    resid = pr - yte
    rho, pv = spearmanr(yte, resid)
    hi = yte > 2.5
    f18 = tr  # placeholder
    f18_mask = te["F18"].values == 1
    res_rows.append({
        "model": name,
        "spearman(resid, exp)": round(rho, 3),
        "p_value": f"{pv:.2g}",
        "n(exp>2.5)": int(hi.sum()),
        "mean_resid exp>2.5": round(resid[hi].mean(), 3) if hi.sum() else None,
        "mean_resid exp<=2.5": round(resid[~hi].mean(), 3),
        "MAE 18F": round(np.abs(resid[f18_mask]).mean(), 3),
        "MAE non-18F": round(np.abs(resid[~f18_mask]).mean(), 3),
    })
rb = pd.DataFrame(res_rows)
rb.to_csv(f"{OUT}/Table_S18_residual_bias.csv", index=False, encoding="utf-8-sig")
print(rb.to_string(index=False))
print("\n测试集 logBB>2.5 的化合物:", int((yte>2.5).sum()), "/86;  最大 logBB =", round(yte.max(),2))
