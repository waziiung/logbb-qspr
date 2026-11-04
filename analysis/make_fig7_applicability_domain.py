# -*- coding: utf-8 -*-
"""生成 Fig.7 适用域 (Applicability Domain, Williams plot) 与 Table 5 指标。
基于选中的 10 个描述符空间，用训练集定义 AD，评估测试集落入比例。
自包含：仅依赖 numpy/pandas/sklearn/matplotlib，不依赖 xgboost/interpret。
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(BASE, "output", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# 1) 读取选中的 10 个描述符
sel = pd.read_csv(os.path.join(BASE, "output", "top10_selected_features.csv"))
feats = sel["feature"].tolist()
print("入选描述符:", feats)

# 2) 读取数据
train = pd.read_csv(os.path.join(BASE, "output", "train_combined.csv"))
test = pd.read_csv(os.path.join(BASE, "output", "test_combined.csv"))
val = pd.read_csv(os.path.join(BASE, "output", "val_combined.csv"))
ytr = train["logBB"].values
yte = test["logBB"].values
yva = val["logBB"].values

# 3) 取 10 描述符，NaN 用训练集中位数填（保证 leverage 可算）
Xtr = train[feats].copy()
Xte = test[feats].copy()
Xva = val[feats].copy()
med = Xtr.median()
Xtr = Xtr.fillna(med)
Xte = Xte.fillna(med)
Xva = Xva.fillna(med)

# 4) 标准化（基于训练集），leverage 在标准空间计算
sc = StandardScaler().fit(Xtr.values)
Xtr_s = sc.transform(Xtr.values)
Xte_s = sc.transform(Xte.values)
Xva_s = sc.transform(Xva.values)

n, p = Xtr_s.shape  # n=训练样本, p=特征数=10
# leverage h_i = x_i^T (X^T X)^{-1} x_i
XtX_inv = np.linalg.inv(Xtr_s.T @ Xtr_s)
Htr = np.einsum("ij,jk,ik->i", Xtr_s, XtX_inv, Xtr_s)
Hte = np.einsum("ij,jk,ik->i", Xte_s, XtX_inv, Xte_s)
Hva = np.einsum("ij,jk,ik->i", Xva_s, XtX_inv, Xva_s)
h_star = 3.0 * (p + 1) / n  # 临界 leverage

# 5) 线性模型（RidgeCV，与闭式公式同族）拟合，算残差
model = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Xtr_s, ytr)
pred_tr = model.predict(Xtr_s)
pred_te = model.predict(Xte_s)
pred_va = model.predict(Xva_s)
res_tr = ytr - pred_tr
res_te = yte - pred_te
res_va = yva - pred_va
rmse_tr = np.sqrt(np.mean(res_tr**2))

# 标准化残差 (Williams plot 标准)
std_res_tr = res_tr / (rmse_tr * np.sqrt(1 - Htr))
std_res_te = res_te / (rmse_tr * np.sqrt(1 - Hte))
std_res_va = res_va / (rmse_tr * np.sqrt(1 - Hva))

# 6) 落入 AD 判定：leverage < h* 且 |标准化残差| < 3
def in_ad(H, sr):
    return (H < h_star) & (np.abs(sr) < 3.0)

mask_tr = in_ad(Htr, std_res_tr)
mask_te = in_ad(Hte, std_res_te)
mask_va = in_ad(Hva, std_res_va)

# 7) 画图
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=150)

ax.scatter(Htr, std_res_tr, s=14, c="#9aa0a6", alpha=0.55, label=f"训练集 (n={n})")
ax.scatter(Hte, std_res_te, s=26, c="#1a73e8", alpha=0.85, label=f"测试集 (n={len(yte)})")
ax.scatter(Hva, std_res_va, s=20, c="#e8710a", alpha=0.8, label=f"验证集 (n={len(yva)})")

# 临界线
ax.axvline(h_star, color="#d93025", ls="--", lw=1.4, label=f"h* = {h_star:.4f}")
ax.axhline(3.0, color="#5f6368", ls=":", lw=1.2)
ax.axhline(-3.0, color="#5f6368", ls=":", lw=1.2)

ax.set_xlabel("Leverage h (基于 10 描述符空间)")
ax.set_ylabel("Standardized residuals")
ax.set_title("Fig.7  Applicability Domain (Williams plot)")
ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
ax.grid(alpha=0.25)
ax.text(0.01, 0.02, f"p={p}, n_train={n}", transform=ax.transAxes, fontsize=8, color="#5f6368")

fig.tight_layout()
OUT = os.path.join(FIG_DIR, "Fig7_applicability_domain.png")
fig.savefig(OUT, dpi=150)
print("保存:", OUT)

# 8) 输出 Table 5 指标
def stats(name, H, sr, mask):
    n_out = int((~mask).sum())
    return (f"{name}: n={len(H)}, in-AD={int(mask.sum())} ({100*mask.mean():.1f}%), "
            f"out-AD={n_out} ({100*(~mask).mean():.1f}%)")

lines = [
    "===== Table 5: Applicability Domain 指标 =====",
    f"特征空间 p = {p} (选中的 10 描述符); 训练样本 n = {n}; 临界 leverage h* = 3(p+1)/n = {h_star:.4f}",
    f"AD 判定: leverage < h* 且 |标准化残差| < 3",
    stats("训练集", Htr, std_res_tr, mask_tr),
    stats("测试集", Hte, std_res_te, mask_te),
    stats("验证集", Hva, std_res_va, mask_va),
]
txt = "\n".join(lines)
print(txt)
with open(os.path.join(BASE, "output", "applicability_domain_table5.txt"), "w", encoding="utf-8") as f:
    f.write(txt + "\n")
print("保存:", os.path.join(BASE, "output", "applicability_domain_table5.txt"))
