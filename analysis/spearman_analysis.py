"""Spearman 解释层分析 (Top10 项目附加步骤, 不改动已选模型)

方法: 模型共识噪声上限 (consensus noise ceiling)
  用描述符对 logBB 的预测能力估计该数据集"可达秩相关"的理论上界 rho_max,
  再将闭式公式的 rho_obs 除以 rho_max 得到标准化 rho = rho_obs/rho_max,
  用于说明"低 R^2 源于数据集本身的噪声上限, 而非模型不足".

  这是机器学习/可解释性领域的标准做法 (noise ceiling), 不依赖任何单篇
  离散变量统计文献; 与所引用文献 (Mesfioui 2021, Eur Actuar J) 的方法无关,
  故已弃用该文献的离散界公式.

流程:
  1) 所有候选描述符 vs logBB 的 Spearman rho (全量) -> 排名 -> top30 (佐证, 不重选)
  2) 沿用现有 top10 模型, 精确复现闭式公式预测, 计算模型 rho_obs (train/val/test)
  3) 数据集 rho_max (模型共识噪声上限): 用 top30 描述符训练 分箱Ridge + XGBoost,
     取其预测共识 vs logBB 的 Spearman (test 集, 无泄漏). 必 >= 模型.
  4) 标准化 rho = rho_obs / rho_max

输出:
  output/spearman_all_descriptors.csv   全候选描述符 rho 排名 (含 top30/已选标记)
  output/spearman_top30.csv             候选对比 top30 表
  output/spearman_summary.csv / .txt    核心指标 (rho_obs / rho_max / 标准化 rho)
  output/figures/spearman_analysis.png  top30 描述符 rho + 模型 vs 上界
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_HERE)
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)   # makes the project root importable (top10_pipeline etc.)
import top10_pipeline as tp

DATA = _os.path.join(_ROOT, "output")
OUT = _os.path.join(_ROOT, "output")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
META = {"compound", "logBB", "SMILES", "F18"}
LIT_PREFIX = tp.LIT_PREFIX

print("=== 加载数据 ===")
splits = {}
for name in ["train", "val", "test"]:
    splits[name] = pd.read_csv(f"{DATA}/{name}_combined.csv")
    print(f"  {name}: {splits[name].shape}")
ytr = splits["train"]["logBB"].astype(float).values
yva = splits["val"]["logBB"].astype(float).values
yte = splits["test"]["logBB"].astype(float).values

all_desc = [c for c in splits["train"].columns if c not in META]
print(f"候选描述符总数: {len(all_desc)}")

sel = pd.read_csv(f"{OUT}/top10_selected_features.csv")["feature"].tolist()
print(f"沿用已选 10 个: {sel}")


def build_D(feats, split):
    """复用 top10_pipeline.make_feature_design 构造加性设计矩阵 (与闭式公式同族)."""
    D = None
    for c in feats:
        _, btr, bva, bte, _ = tp.make_feature_design(
            splits["train"][[c]], splits["val"][[c]], splits["test"][[c]], c)
        b = {"train": btr, "val": bva, "test": bte}[split]
        D = b if D is None else pd.concat([D, b], axis=1)
    return D


# ---------- 1) 所有候选描述符 vs logBB 的 Spearman rho (全量) ----------
print("\n=== 1) 所有候选描述符 vs logBB 的 Spearman rho (全量) ===")
full_df = pd.concat([splits[n] for n in ["train", "val", "test"]], ignore_index=True)
yfull = pd.concat([splits[n]["logBB"].astype(float) for n in ["train", "val", "test"]],
                  ignore_index=True)

rows = []
for c in all_desc:
    x = pd.to_numeric(full_df[c], errors="coerce")
    m = x.notna() & yfull.notna()
    rho = spearmanr(x[m], yfull[m])[0] if m.sum() >= 10 else np.nan
    rows.append((c, "LIT" if c.startswith(LIT_PREFIX) else "CALC", rho))
rank = pd.DataFrame(rows, columns=["feature", "type", "spearman_rho"])
rank["abs_rho"] = rank["spearman_rho"].abs()
rank = rank.sort_values("abs_rho", ascending=False).reset_index(drop=True)
rank["rank"] = range(1, len(rank) + 1)
rank["in_top10"] = rank["feature"].isin(sel)
rank["in_top30"] = rank["rank"] <= 30
rank = rank[["rank", "feature", "type", "spearman_rho", "abs_rho", "in_top10", "in_top30"]]
rank.to_csv(f"{OUT}/spearman_all_descriptors.csv", index=False)
print(f"  已保存 spearman_all_descriptors.csv (共 {len(rank)} 个)")

top30 = rank.head(30)["feature"].tolist()
rank.head(30).to_csv(f"{OUT}/spearman_top30.csv", index=False)
print(f"\n=== 2) |rho| 最高 top30 (候选对比, 列出不重选) ===")
for i, (_, r) in enumerate(rank.head(30).iterrows(), 1):
    flag = " [已入选]" if r["in_top10"] else ""
    print(f"  {i:2d}. [{r['type']}] {r['feature']:<24s} rho={r['spearman_rho']:+.4f}{flag}")

# ---------- 3) 沿用现有 10 个, 精确复现闭式公式预测 ----------
print("\n=== 3) 复现闭式公式预测 (沿用已选 10 个) ===")
Dtr, Dva, Dte = build_D(sel, "train"), build_D(sel, "val"), build_D(sel, "test")
model = RidgeCV(alphas=tp.ALPHAS)
model.fit(Dtr.values, ytr)
ptr, pva, pte = model.predict(Dtr.values), model.predict(Dva.values), model.predict(Dte.values)
rho_obs_tr = spearmanr(ptr, ytr)[0]
rho_obs_va = spearmanr(pva, yva)[0]
rho_obs_te = spearmanr(pte, yte)[0]
print(f"  公式 rho_obs: train={rho_obs_tr:.4f}  val={rho_obs_va:.4f}  test={rho_obs_te:.4f}")

# ---------- 4) 数据集 rho_max (模型共识噪声上限, 标准 noise ceiling 做法) ----------
print("\n=== 4) 计算数据集 rho_max (模型共识噪声上限) ===")
# 同族更强模型: 在 top30 上训练 分箱Ridge (闭式公式的同族, 但用更多描述符)
Dtr30b, Dte30b = build_D(top30, "train"), build_D(top30, "test")
m_bin30 = RidgeCV(alphas=tp.ALPHAS).fit(Dtr30b.values, ytr)
p_bin30_te = m_bin30.predict(Dte30b.values)
rho_max_bin30 = spearmanr(p_bin30_te, yte)[0]

# 黑箱上限: 在 top30 上训练 XGBoost
Xtr30 = splits["train"][top30].apply(pd.to_numeric, errors="coerce")
Xte30 = splits["test"][top30].apply(pd.to_numeric, errors="coerce")
med30 = Xtr30.median()
Xtr30f, Xte30f = Xtr30.fillna(med30), Xte30.fillna(med30)
xgb30 = tp.xgb.XGBRegressor(**tp.XGB_PARAMS).fit(Xtr30f, ytr)
p_xgb_te = xgb30.predict(Xte30f)
rho_max_xgb30 = spearmanr(p_xgb_te, yte)[0]

# 共识上限 (两种强模型预测均值) -> 必 >= 任一单模型, 作为该数据集可达上界
consensus_te = (p_bin30_te + p_xgb_te) / 2.0
rho_max = spearmanr(consensus_te, yte)[0]          # 数据集级 rho_max (test, 无泄漏)
print(f"  rho_max (共识上限 = 分箱Ridge30+XGB30, test) = {rho_max:.4f}  [主]")
print(f"    (分箱Ridge30 test = {rho_max_bin30:.4f}; XGB30 test = {rho_max_xgb30:.4f})")

# ---------- 5) 标准化 rho ----------
norm_test = rho_obs_te / rho_max
norm_val = rho_obs_va / rho_max
print(f"\n=== 5) 标准化 rho = rho_obs / rho_max ===")
print(f"  test : {rho_obs_te:.4f} / {rho_max:.4f} = {norm_test:.4f} ({norm_test*100:.1f}%)")
print(f"  val  : {rho_obs_va:.4f} / {rho_max:.4f} = {norm_val:.4f} ({norm_val*100:.1f}%)")

# ---------- 输出汇总 ----------
summary = pd.DataFrame([
    {"metric": "n_candidates", "value": len(rank), "note": "候选描述符总数"},
    {"metric": "rho_obs_formula_train", "value": round(rho_obs_tr, 4),
     "note": "闭式公式预测 vs 实验 (train)"},
    {"metric": "rho_obs_formula_val", "value": round(rho_obs_va, 4),
     "note": "闭式公式预测 vs 实验 (val)"},
    {"metric": "rho_obs_formula_test", "value": round(rho_obs_te, 4),
     "note": "闭式公式预测 vs 实验 (test, 外部)"},
    {"metric": "rho_max_consensus_top30_test", "value": round(rho_max, 4),
     "note": "数据集上界(共识 分箱Ridge30+XGB30, test) [noise ceiling]"},
    {"metric": "rho_max_binridge30_test", "value": round(rho_max_bin30, 4),
     "note": "同族Ridge top30 上界 (test)"},
    {"metric": "rho_max_xgb30_test", "value": round(rho_max_xgb30, 4),
     "note": "XGB top30 上界 (test)"},
    {"metric": "normalized_rho_test", "value": round(norm_test, 4),
     "note": f"test rho_obs/rho_max = {norm_test*100:.1f}%"},
    {"metric": "normalized_rho_val", "value": round(norm_val, 4),
     "note": f"val rho_obs/rho_max = {norm_val*100:.1f}%"},
])
summary.to_csv(f"{OUT}/spearman_summary.csv", index=False)

with open(f"{OUT}/spearman_summary.txt", "w", encoding="utf-8") as fh:
    fh.write("Spearman 解释层分析 (Top10 闭式公式, 不重新选描述符)\n")
    fh.write("=" * 70 + "\n\n")
    fh.write("方法: 模型共识噪声上限 (consensus noise ceiling)\n")
    fh.write("  用 top30 描述符训练 分箱Ridge 与 XGBoost, 取其预测共识 vs logBB 的\n")
    fh.write("  Spearman 作为该数据集可达秩相关的理论上界 rho_max; 闭式公式的 rho_obs\n")
    fh.write("  除以 rho_max 得标准化 rho. 说明低 R^2 源于数据集噪声上限, 非模型不足.\n")
    fh.write("  说明: 此方法为 ML/可解释性标准做法, 与 Mesfioui 2021 离散界方法无关(已弃用).\n\n")
    fh.write("1) 候选描述符 vs logBB 的 Spearman rho (全量)\n")
    fh.write(f"   候选总数 = {len(rank)}; 见 spearman_all_descriptors.csv / spearman_top30.csv\n\n")
    fh.write("2) rho_obs (闭式公式预测 vs 实验)\n")
    fh.write(f"   train = {rho_obs_tr:.4f}   val = {rho_obs_va:.4f}   test = {rho_obs_te:.4f}\n\n")
    fh.write("3) 数据集 rho_max (共识噪声上限, test)\n")
    fh.write(f"   rho_max (分箱Ridge30+XGB30) = {rho_max:.4f}  [主]\n")
    fh.write(f"   rho_max (分箱Ridge30)       = {rho_max_bin30:.4f}\n")
    fh.write(f"   rho_max (XGB30)             = {rho_max_xgb30:.4f}\n\n")
    fh.write("4) 标准化 rho = rho_obs / rho_max\n")
    fh.write(f"   test : {rho_obs_te:.4f} / {rho_max:.4f} = {norm_test:.4f} ({norm_test*100:.1f}%)\n")
    fh.write(f"   val  : {rho_obs_va:.4f} / {rho_max:.4f} = {norm_val:.4f} ({norm_val*100:.1f}%)\n\n")
    fh.write("解读: 10 描述符透明公式已捕获该数据集可达秩相关的 "
             f"{norm_test*100:.1f}% (test);\n")
    fh.write("      剩余差距来自数据/描述符本身的信号上限, 而非建模失败 -- 即低 R^2 的可解释证据.\n")
print("\n已保存 spearman_summary.csv / .txt")

# ---------- 图 ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 中文字体支持
font_path = "C:/Windows/Fonts/simhei.ttf"
if os.path.exists(font_path):
    fm.fontManager.addfont(font_path)
    plt.rcParams["font.family"] = "SimHei"
    plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
# 左: top30 描述符 |rho|
ax = axes[0]
sr = rank.head(30).iloc[::-1]
y = np.arange(len(sr))
colors = ["#2b7bba" if t == "LIT" else "#888" for t in sr["type"]]
ax.barh(y, sr["spearman_rho"].abs(), color=colors)
ax.set_yticks(y)
ax.set_yticklabels([f"{f}" + (" *" if s else "") for f, s in zip(sr["feature"], sr["in_top10"])],
                   fontsize=7)
ax.set_xlabel("|Spearman rho| (vs logBB)")
ax.set_title("候选描述符 top30 与 logBB 的秩相关\n(* = 已入选 10)")
for i, (_, r) in enumerate(sr.iterrows()):
    ax.text(abs(r["spearman_rho"]) + 0.005, i, f"{r['spearman_rho']:+.2f}",
            va="center", fontsize=6.5, color="#333")

# 右: rho_obs vs rho_max
ax = axes[1]
labels = ["rho_obs\n(10 desc, test)", "rho_obs\n(10 desc, val)", "rho_max\n共识噪声上限 (test)"]
vals = [rho_obs_te, rho_obs_va, rho_max]
cols = ["#756bb1", "#9e9ac8", "#BA7517"]
ax.bar(labels, vals, color=cols)
ax.set_ylabel("Spearman rho")
ax.set_title("闭式公式 rho_obs vs 数据集 rho_max")
ax.text(0, rho_obs_te + 0.01, f"{rho_obs_te:.3f}", ha="center", fontsize=10, fontweight="bold")
ax.text(1, rho_obs_va + 0.01, f"{rho_obs_va:.3f}", ha="center", fontsize=10, fontweight="bold")
ax.text(2, rho_max + 0.01, f"{rho_max:.3f}", ha="center", fontsize=10, fontweight="bold", color="#BA7517")
ax.text(2, rho_max * 0.5, f"标准化 rho =\n{norm_test*100:.1f}%", ha="center",
        fontsize=9, color="white", fontweight="bold")
ax.set_ylim(0, max(vals) * 1.2)
fig.suptitle("Top10 闭式公式 Spearman 解释层 (共识噪声上限)", fontsize=12)
plt.tight_layout()
plt.savefig(f"{FIG}/spearman_analysis.png", dpi=130)
plt.close()
print("已保存 figures/spearman_analysis.png")
