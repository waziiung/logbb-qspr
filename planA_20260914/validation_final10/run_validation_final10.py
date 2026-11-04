# -*- coding: utf-8 -*-
"""
对 top10_pipeline 选出的最终 10 个描述符(6 LIT_ + 4 CALC)做论文级稳健性验证:
  Bootstrap 200 + Y-randomization 100 + Williams 适用域
三路模型: ①每描述符函数加性公式(RidgeCV) ②XGBoost ③EBM
所有数字仅基于真实 7 月产物 output/{train,val,test}_combined.csv 与 top10_selected_features.csv
"""
import os, sys, warnings, json
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import xgboost as xgb
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import RidgeCV
from scipy.stats import spearmanr
from interpret.glassbox import ExplainableBoostingRegressor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "output")
PLAN = os.path.join(ROOT, "planA_20260914", "validation_final10")
sys.path.insert(0, ROOT)
from top10_pipeline import make_feature_design, forward_select, ALPHAS
from config import XGB_PARAMS

# ---- 最终 10 个描述符(真实产物) ----
sel = pd.read_csv(os.path.join(OUT, "top10_selected_features.csv"))["feature"].tolist()
print("最终特征集(%d):" % len(sel), sel)
LIT_PREFIX = "LIT_"

def load(name):
    df = pd.read_csv(os.path.join(OUT, f"{name}_combined.csv"))
    X = df[sel].apply(pd.to_numeric, errors="coerce")
    y = df["logBB"].astype(float).values
    return df, X, y

tr_df, Xtr, ytr = load("train")
va_df, Xva, yva = load("val")
te_df, Xte, yte = load("test")
n_tr, p = Xtr.shape[0], Xtr.shape[1]
print("splits train/val/test:", Xtr.shape, Xva.shape, Xte.shape)

rng = np.random.default_rng(42)

# ===== ① 公式设计矩阵(原始训练集定边) =====
def build_design():
    Ds = []
    for f in sel:
        _, btr, bva, bte, _ = make_feature_design(
            tr_df[[f]], va_df[[f]], te_df[[f]], f)
        Ds.append(btr)
    return pd.concat(Ds, axis=1)

# 预计算原始设计
Dtr = build_design()
Dte = None
for f in sel:
    _, btr, bva, bte, _ = make_feature_design(tr_df[[f]], va_df[[f]], te_df[[f]], f)
    Dte = bte if Dte is None else pd.concat([Dte, bte], axis=1)
def design_for_subset(sub_df):
    Ds = []
    for f in sel:
        _, btr, _, _, _ = make_feature_design(
            sub_df[[f]], va_df[[f]], te_df[[f]], f)
        Ds.append(btr)
    return pd.concat(Ds, axis=1)

# ===== 模型工厂 =====
def fit_formula(D, y):
    m = RidgeCV(alphas=ALPHAS).fit(D.values, y)
    return m
def fit_xgb(X, y):
    return xgb.XGBRegressor(**XGB_PARAMS).fit(X, y)
def fit_ebm(X, y):
    return ExplainableBoostingRegressor(
        feature_names=sel, interactions=10, max_rounds=2000,
        learning_rate=0.01, random_state=42, min_samples_leaf=5,
        outer_bags=8).fit(X, y)

models = {
    "formula": {
        "fit": lambda idx, y: fit_formula(Dtr.iloc[idx], y),
        "pred": lambda m, Xs: m.predict(Dte.values),
        "need_idx": True,
    },
    "xgboost": {
        "fit": lambda idx, y: fit_xgb(Xtr.iloc[idx], y),
        "pred": lambda m, _: m.predict(Xte),
        "need_idx": True,
    },
    "ebm": {
        "fit": lambda idx, y: fit_ebm(Xtr.iloc[idx], y),
        "pred": lambda m, _: m.predict(Xte),
        "need_idx": True,
    },
}

# ===== Bootstrap 200 / Y-random 100 =====
bs_rows, yr_rows = [], []
N_BS, N_YR = 200, 100
for name, spec in models.items():
    print(f"\n=== {name}: Bootstrap {N_BS} + Y-random {N_YR} ===")
    bs, yr = [], []
    for i in range(N_BS):
        idx = rng.integers(0, n_tr, n_tr)
        m = spec["fit"](idx, ytr[idx])
        bs.append(r2_score(yte, spec["pred"](m, idx)))
    for i in range(N_YR):
        yp = rng.permutation(ytr)
        m = spec["fit"](np.arange(n_tr), yp)
        yr.append(r2_score(yte, spec["pred"](m, None)))
    bs, yr = np.array(bs), np.array(yr)
    bs_rows.append({"model": name, "bs_mean": round(bs.mean(),4),
                    "bs_low": round(np.percentile(bs,2.5),4),
                    "bs_high": round(np.percentile(bs,97.5),4)})
    yr_rows.append({"model": name, "yr_mean": round(yr.mean(),4),
                    "yr_max": round(yr.max(),4)})
    print(f"  Bootstrap TestR2 mean={bs.mean():.4f} 95%CI=[{np.percentile(bs,2.5):.4f},{np.percentile(bs,97.5):.4f}]")
    print(f"  Y-random TestR2 mean={yr.mean():.4f} max={yr.max():.4f}")

pd.DataFrame(bs_rows).to_csv(os.path.join(PLAN,"bootstrap_final10.csv"), index=False)
pd.DataFrame(yr_rows).to_csv(os.path.join(PLAN,"yrandom_final10.csv"), index=False)

# ===== Williams 适用域(描述符空间, 模型无关) =====
Xtr_m = Xtr.fillna(Xtr.median()).values
Xte_m = Xte.fillna(Xtr.median()).values   # 统一用训练集中位数(与测试集规则一致; 实测域外结果不变)
Xa = np.hstack([np.ones((n_tr,1)), Xtr_m])          # 含截距
Xt = np.hstack([np.ones((len(Xte_m),1)), Xte_m])
XtX_inv = np.linalg.inv(Xa.T @ Xa)
h_train = np.einsum('ij,jk,ik->i', Xa, XtX_inv, Xa)
h_test = np.einsum('ij,jk,ik->i', Xt, XtX_inv, Xt)
# 杠杆值阈值: 3*(p+1)/n（Williams 惯例；p 为描述符数，设计矩阵含截距共 p+1 个参数）
h_star = 3 * (p + 1) / n_tr
print(f"\n=== Williams 适用域 ===  h* = 3(p+1)/n = {h_star:.4f}")
print(f"  训练集中 h>h*: {int((h_train>h_star).sum())}/{n_tr}")
print(f"  测试集中 h>h*: {int((h_test>h_star).sum())}/{len(Xte_m)}")
pd.DataFrame({
    "dataset": ["train"]*n_tr + ["test"]*len(Xte_m),
    "leverage": np.concatenate([h_train, h_test]),
    "outside_domain": np.concatenate([h_train>h_star, h_test>h_star]),
}).to_csv(os.path.join(PLAN,"williams_final10.csv"), index=False)

# Williams 残差图(以 XGBoost 为主模型)
xgb_m = fit_xgb(Xtr, ytr)
pred = xgb_m.predict(Xte)
resid = yte - pred
std_resid = resid / (resid.std() * np.sqrt(1 - h_test))
williams_fig = pd.DataFrame({
    "leverage": h_test, "std_resid": std_resid,
    "outside_domain": h_test > h_star,
    "abs_std_resid_gt3": np.abs(std_resid) > 3})
williams_fig.to_csv(os.path.join(PLAN,"williams_xgb_test.csv"), index=False)
print(f"  测试集 |标准化残差|>3 的点: {int((np.abs(std_resid)>3).sum())}")

# ===== 汇总 =====
summary = {
    "final_features": sel,
    "n_train": n_tr, "n_val": len(Xva), "n_test": len(Xte),
    "h_star": round(h_star,4),
    "test_outside_domain": int((h_test>h_star).sum()),
    "bootstrap": bs_rows, "yrandom": yr_rows,
}
with open(os.path.join(PLAN,"validation_final10_summary.json"),"w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
with open(os.path.join(PLAN,"validation_final10_summary.txt"),"w",encoding="utf-8") as f:
    f.write("最终10描述符 稳健性验证 (top10_pipeline 特征集)\n")
    f.write("="*60+"\n")
    f.write("特征: "+", ".join(sel)+"\n")
    f.write(f"train/val/test = {n_tr}/{len(Xva)}/{len(Xte)}\n\n")
    f.write("Bootstrap 200 (Test R2 分布):\n")
    for r in bs_rows:
        f.write(f"  {r['model']:<8s} mean={r['bs_mean']:.4f} 95%CI=[{r['bs_low']:.4f},{r['bs_high']:.4f}]\n")
    f.write("\nY-randomization 100 (Test R2 应≈0):\n")
    for r in yr_rows:
        f.write(f"  {r['model']:<8s} mean={r['yr_mean']:.4f} max={r['yr_max']:.4f}\n")
    f.write(f"\nWilliams 适用域 h*={h_star:.4f}: 测试集 {int((h_test>h_star).sum())}/{len(Xte_m)} 在域外\n")
print("\n已保存 validation_final10 全部结果 ->", PLAN)
