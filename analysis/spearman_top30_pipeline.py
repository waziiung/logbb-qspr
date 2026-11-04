# -*- coding: utf-8 -*-
# 混合候选池 -> 筛选 <=10 个描述符 -> 三路模型
#   候选池 = spearman top30(计算侧按单变量秩相关预筛) + 全部 54 个文献权威描述符(LIT_)
#   选特征: 每描述符分箱设计矩阵 + RidgeCV 5折CV 前向选择, VIF<10 去共线, 封顶 10
#   三路(同一组 <=10 描述符):
#     ① 每描述符独立函数(分段/分类)加权加性公式 (无交互项)
#     ② XGBoost (原生 NaN) + SHAP
#     ③ EBM (原生 NaN) + 每特征形状函数
# 输出目录: output/spearman_top30/  (不覆盖原 top10 结果)
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_HERE)
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)   # makes the project root importable (top10_pipeline etc.)
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.model_selection import cross_val_score
from scipy.stats import spearmanr
import xgboost as xgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from config import XGB_PARAMS
except Exception:
    XGB_PARAMS = dict(n_estimators=300, max_depth=5, learning_rate=0.05,
                      subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                      random_state=42, n_jobs=-1)

DATA = _os.path.join(_ROOT, "output")
OUT = _os.path.join(_ROOT, "output", "spearman_top30")        # 独立输出目录
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
LIT_PREFIX = "LIT_"
META = ["compound", "logBB", "SMILES", "F18"]
RANK_CSV = _os.path.join(_ROOT, "output", "spearman_all_descriptors.csv")   # spearman 排名(提供 top30)
MAX_FEAT = 10
ALPHAS = np.logspace(-3, 3, 13)


def decide_mode(vals):
    s = pd.Series(vals).dropna()
    uniq = s.unique()
    if len(uniq) <= 12 and np.all(np.equal(np.mod(np.asarray(uniq, float), 1), 0)):
        return "categorical", sorted(uniq.tolist())
    return "continuous", None


def make_feature_design(Xtr, Xva, Xte, f):
    mode, levels = decide_mode(Xtr[f])
    if mode == "categorical":
        all_levels = list(levels)
        col_names = [f"{f}__L{repr(lv)}" for lv in all_levels] + [f"{f}__NaN"]
        def tf(X):
            frames = [(X[f] == lv).astype(float).reset_index(drop=True) for lv in all_levels]
            frames.append(X[f].isna().astype(float).reset_index(drop=True))
            dd = pd.concat(frames, axis=1); dd.columns = col_names
            return dd
        struct = [(nm, "categorical", (lv if lv != "NaN" else "NaN"), (lv if lv != "NaN" else "NaN"))
                  for lv, nm in zip(all_levels + ["NaN"], col_names)]
    else:
        v = Xtr[f].dropna().values.astype(float)
        nb = min(12, max(4, max(1, len(np.unique(v)) // 10)))
        qs = np.unique(np.quantile(v, np.linspace(0, 1, nb + 1)))
        if len(qs) < 3:
            qs = np.array([v.min(), v.max()])
        nseg = len(qs) - 1
        col_names = [f"{f}__bin{b}" for b in range(nseg)] + [f"{f}__NaN"]
        def tf(X, qs=qs, nseg=nseg):
            cut = pd.cut(X[f], bins=qs, labels=False, include_lowest=True, duplicates="drop")
            cut = cut.fillna(nseg).astype(int)
            frames = [(cut == b).astype(float).reset_index(drop=True) for b in range(nseg + 1)]
            dd = pd.concat(frames, axis=1); dd.columns = col_names
            return dd
        struct = []
        for b in range(nseg):
            struct.append((col_names[b], "continuous", float(qs[b]), float(qs[b + 1])))
        struct.append((col_names[-1], "continuous", "NaN", "NaN"))
    return col_names, tf(Xtr), tf(Xva), tf(Xte), struct


def max_vif(X):
    X = np.asarray(X, float)
    if X.shape[1] == 0:
        return 0.0
    p = X.shape[1]
    worst = 1.0
    for i in range(p):
        yv = X[:, i]; Xv = np.delete(X, i, axis=1)
        if np.all(np.isnan(Xv)) or np.nanstd(Xv) == 0:
            worst = max(worst, 1.0); continue
        m = ~np.isnan(yv)
        if m.sum() < 5:
            continue
        lr = LinearRegression().fit(np.nan_to_num(Xv[m]), yv[m])
        r2 = lr.score(np.nan_to_num(Xv[m]), yv[m])
        worst = max(worst, 1.0 / (1 - r2) if r2 < 1 else 1e6)
    return worst


def forward_select(train, ytr, cands, blocks, max_feat=10):
    selected, rem = [], list(cands)
    while len(selected) < max_feat and rem:
        best, best_cv = None, -1e9
        for c in rem:
            rawset = selected + [c]
            Xv = train[rawset].apply(pd.to_numeric, errors="coerce")
            med = Xv.median(); Xv = Xv.fillna(med).values
            if np.isnan(Xv).any():
                continue
            if max_vif(Xv) > 10:
                continue
            D = pd.concat([blocks[s] for s in rawset], axis=1)
            cv = cross_val_score(RidgeCV(alphas=ALPHAS), D.values, ytr, cv=5, scoring="r2")
            if cv.mean() > best_cv:
                best_cv, best = cv.mean(), c
        if best is None:
            break
        selected.append(best); rem.remove(best)
        print(f"  + {best:<22s} CV5_R2={best_cv:.4f}")
    return selected


def main():
    print("=== 加载组合 CSV ===")
    splits = {}
    for name in ["train", "val", "test"]:
        df = pd.read_csv(f"{DATA}/{name}_combined.csv")
        splits[name] = df
        print(f"  {name}: {df.shape}")
    ytr = splits["train"]["logBB"].astype(float).values
    yva = splits["val"]["logBB"].astype(float).values
    yte = splits["test"]["logBB"].astype(float).values

    # ---- 候选池: spearman top30 + 全部 LIT_ ----
    lit_cols = [c for c in splits["train"].columns if c.startswith(LIT_PREFIX)]
    rho_df = pd.read_csv(RANK_CSV)
    sp_top30 = rho_df[rho_df["in_top30"]]["feature"].tolist()
    sp_top30 = [c for c in sp_top30 if c in splits["train"].columns]
    cands = list(dict.fromkeys(sp_top30 + lit_cols))   # 保持顺序, 去重
    print(f"\n候选池: {len(cands)} (spearman top30 {len(sp_top30)} + LIT_ {len(lit_cols)})")

    print("预计算每描述符分箱设计块 ...")
    blocks = {}
    for c in cands:
        _, btr, _, _, _ = make_feature_design(
            splits["train"][[c]], splits["val"][[c]], splits["test"][[c]], c)
        blocks[c] = btr

    print(f"\n=== 前向选择 (RidgeCV 5折CV, VIF<10, 封顶 {MAX_FEAT}) ===")
    selected = forward_select(splits["train"], ytr, cands, blocks, MAX_FEAT)
    print(f"\n最终入选 {len(selected)} 个描述符:")
    for i, f in enumerate(selected, 1):
        tag = "LIT" if f.startswith(LIT_PREFIX) else "CALC"
        print(f"  {i:2d}. [{tag}] {f}")

    corr_tgt = {}
    for f in selected:
        v = pd.to_numeric(splits["train"][f], errors="coerce").dropna()
        yv = pd.Series(ytr).loc[v.index]
        corr_tgt[f] = abs(spearmanr(v, yv)[0]) if len(v) > 5 else np.nan

    # ---------- ① 每描述符独立函数加权公式 ----------
    print("\n=== ① 每描述符函数加权加性公式 ===")
    col_tr, Dtr, Dva, Dte, structures = [], None, None, None, {}
    for f in selected:
        cn, btr, bva, bte, st = make_feature_design(
            splits["train"][[f]], splits["val"][[f]], splits["test"][[f]], f)
        col_tr.append(btr); structures[f] = st
        if Dtr is None:
            Dtr, Dva, Dte = btr, bva, bte
        else:
            Dtr = pd.concat([Dtr, btr], axis=1)
            Dva = pd.concat([Dva, bva], axis=1)
            Dte = pd.concat([Dte, bte], axis=1)
    model = RidgeCV(alphas=ALPHAS)
    model.fit(Dtr.values, ytr)
    coef = dict(zip(Dtr.columns, model.coef_))
    intercept = float(model.intercept_)
    recon = float(np.max(np.abs(model.predict(Dtr.values) - (intercept + Dtr.values @ model.coef_))))
    print(f"  复现校验(最大误差)={recon:.2e} {'精确' if recon < 1e-9 else '偏差!'}")

    def ev(Dd, yy, name):
        p = model.predict(Dd.values)
        return {"set": name, "n": len(yy), "R2": round(r2_score(yy, p), 4),
                "MAE": round(mean_absolute_error(yy, p), 4),
                "RMSE": round(np.sqrt(mean_squared_error(yy, p)), 4)}
    rows_f = [ev(Dtr, ytr, "train"), ev(Dva, yva, "val"), ev(Dte, yte, "test")]
    cv_f = cross_val_score(model, Dtr.values, ytr, cv=5, scoring="r2")
    print("  性能:", rows_f, f" CV5={cv_f.mean():.4f}+-{cv_f.std():.3f}")

    frows, readable = [], [f"logBB ≈ {intercept:+.4f}",
        "      + Σ_每个描述符 [ 该描述符所处段/类的权值 w ]", "",
        "各描述符的独立函数（分段 / 分类）:", ""]
    for f in selected:
        readable.append(f"■ {f}  [{ 'LIT' if f.startswith(LIT_PREFIX) else 'CALC' }]")
        for (nm, mode, lo, hi) in structures[f]:
            w = coef.get(nm, 0.0)
            if mode == "categorical":
                rng = "x 缺失(NaN)" if lo == "NaN" else f"x = {lo}"
            else:
                rng = "x 缺失(NaN)" if lo == "NaN" else f"{float(lo):.4g} < x <= {float(hi):.4g}"
            readable.append(f"    w = {w:+.4f}   当 {rng}")
            frows.append({"feature": f, "form": mode, "bin_or_level": str(rng), "weight": round(float(w), 4)})
        readable.append("")
    pd.DataFrame(rows_f).to_csv(f"{OUT}/top30_formula_performance.csv", index=False)
    pd.DataFrame(frows).to_csv(f"{OUT}/top30_formula.csv", index=False)
    with open(f"{OUT}/top30_formula.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(readable))
    pd.DataFrame({"logBB_true": yte, "logBB_pred": model.predict(Dte.values)}).to_csv(
        f"{OUT}/top30_formula_test_predictions.csv", index=False)
    print("  已保存 top30_formula.txt/.csv / _performance.csv")

    # ---------- ② XGBoost ----------
    print("\n=== ② XGBoost ===")
    Xtr_s = splits["train"][selected].apply(pd.to_numeric, errors="coerce")
    Xva_s = splits["val"][selected].apply(pd.to_numeric, errors="coerce")
    Xte_s = splits["test"][selected].apply(pd.to_numeric, errors="coerce")
    xgb_model = xgb.XGBRegressor(**XGB_PARAMS)
    xgb_model.fit(Xtr_s, ytr)
    def xgb_ev(X, yy, name):
        p = xgb_model.predict(X)
        return {"set": name, "n": len(yy), "R2": round(r2_score(yy, p), 4),
                "MAE": round(mean_absolute_error(yy, p), 4),
                "RMSE": round(np.sqrt(mean_squared_error(yy, p)), 4)}
    cv_x = cross_val_score(xgb.XGBRegressor(**XGB_PARAMS), Xtr_s, ytr, cv=5, scoring="r2")
    rows_x = [xgb_ev(Xtr_s, ytr, "train"), xgb_ev(Xva_s, yva, "val"), xgb_ev(Xte_s, yte, "test")]
    print("  性能:", rows_x, f" CV5={cv_x.mean():.4f}+-{cv_x.std():.3f}")
    pd.DataFrame(rows_x).to_csv(f"{OUT}/top30_xgboost_performance.csv", index=False)
    pd.DataFrame({"logBB_true": yte, "logBB_pred": xgb_model.predict(Xte_s)}).to_csv(
        f"{OUT}/top30_xgboost_test_predictions.csv", index=False)
    try:
        import shap
        med = Xtr_s.median()
        Xtr_v = Xtr_s.fillna(med); Xte_v = Xte_s.fillna(med)
        exp = shap.TreeExplainer(xgb_model)
        sv = exp.shap_values(Xte_v.values)
        imp = pd.DataFrame({"feature": selected, "mean_abs_shap": np.abs(sv).mean(axis=0)})
        imp = imp.sort_values("mean_abs_shap", ascending=False)
        imp.to_csv(f"{OUT}/top30_xgboost_shap.csv", index=False)
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 4))
        plt.barh(imp["feature"][::-1], imp["mean_abs_shap"][::-1], color="#2b7bba")
        plt.xlabel("mean |SHAP|"); plt.title("XGBoost 描述符重要性 (混合候选池 Top30)")
        plt.tight_layout(); plt.savefig(f"{FIG}/top30_xgboost_shap_bar.png", dpi=130); plt.close()
        print("  已保存 SHAP 排名与图")
    except Exception as e:
        print("  SHAP 跳过:", e)

    # ---------- ③ EBM ----------
    print("\n=== ③ EBM (可解释提升机) ===")
    from interpret.glassbox import ExplainableBoostingRegressor
    ebm = ExplainableBoostingRegressor(feature_names=selected, interactions=10,
                                        max_rounds=2000, learning_rate=0.01,
                                        random_state=42, min_samples_leaf=5, outer_bags=8)
    ebm.fit(Xtr_s, ytr)
    pred_tr, pred_va, pred_te = ebm.predict(Xtr_s), ebm.predict(Xva_s), ebm.predict(Xte_s)
    def ebm_ev(p, yy, name):
        return {"set": name, "n": len(yy), "R2": round(r2_score(yy, p), 4),
                "MAE": round(mean_absolute_error(yy, p), 4),
                "RMSE": round(np.sqrt(mean_squared_error(yy, p)), 4)}
    try:
        cv_e = cross_val_score(ebm, Xtr_s, ytr, cv=5, scoring="r2")
    except Exception:
        cv_e = np.array([np.nan])
    rows_e = [ebm_ev(pred_tr, ytr, "train"), ebm_ev(pred_va, yva, "val"), ebm_ev(pred_te, yte, "test")]
    print("  性能:", rows_e, f" CV5={cv_e.mean():.4f}+-{cv_e.std():.3f}")
    pd.DataFrame(rows_e).to_csv(f"{OUT}/top30_ebm_performance.csv", index=False)
    pd.DataFrame({"logBB_true": yte, "logBB_pred": pred_te}).to_csv(
        f"{OUT}/top30_ebm_test_predictions.csv", index=False)
    try:
        if hasattr(ebm, "get_term_names"):
            term_names = ebm.get_term_names()
        else:
            term_names = list(ebm.term_names_)
        erows, single = [], []
        for t, tname in enumerate(term_names):
            scores = np.asarray(ebm.term_scores_[t], dtype=float).ravel()
            bins = ebm.term_bins_[t] if hasattr(ebm, "term_bins_") else None
            if " & " in tname:
                erows.append([tname, "interaction-term", round(float(np.sum(np.abs(scores))), 6)])
                continue
            single.append((t, tname))
            if bins is None or len(bins) == 0:
                for b in range(len(scores)):
                    erows.append([tname, f"level{b}", round(float(scores[b]), 6)])
            else:
                for b in range(len(scores)):
                    if b == 0:
                        erows.append([tname, "missing", round(float(scores[b]), 6)])
                    elif b < len(bins):
                        erows.append([tname, f"[{bins[b-1]:.4g},{bins[b]:.4g})", round(float(scores[b]), 6)])
                    else:
                        erows.append([tname, f"[{bins[-1]:.4g},inf)", round(float(scores[b]), 6)])
        pd.DataFrame(erows, columns=["term", "bin_or_level", "weight"]).to_csv(
            f"{OUT}/top30_ebm_shapelike.csv", index=False)
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        n_plot = len(single)
        if n_plot:
            cols = min(5, n_plot); rws = (n_plot + cols - 1) // cols
            fig, axes = plt.subplots(rws, cols, figsize=(cols * 2.6, rws * 2.2))
            axes = np.atleast_1d(axes).flatten()
            for ax, (t, n) in zip(axes, single):
                sc = np.asarray(ebm.term_scores_[t], dtype=float).ravel()
                ax.plot(np.arange(len(sc)), sc, "-o", ms=3, color="#e6550d")
                ax.axhline(0, color="gray", lw=0.5); ax.set_title(n, fontsize=8); ax.tick_params(labelsize=6)
            for ax in axes[n_plot:]:
                ax.axis("off")
            plt.tight_layout(); plt.savefig(f"{FIG}/top30_ebm_global_shapelike.png", dpi=130); plt.close()
        print(f"  EBM 形状函数项: {n_plot} 单特征, {sum(' & ' in n for n in term_names)} 交互项")
    except Exception as e:
        print("  EBM 形状函数提取失败:", e)

    # ---------- 散点图 ----------
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    for tag, p, title in [("formula", model.predict(Dte.values), "① 每描述符函数公式"),
                           ("xgboost", xgb_model.predict(Xte_s), "② XGBoost"),
                           ("ebm", pred_te, "③ EBM")]:
        plt.figure(figsize=(5, 5))
        plt.scatter(yte, p, s=18, alpha=0.7, color="#756bb1")
        lim = [min(yte.min(), p.min()) - 0.5, max(yte.max(), p.max()) + 0.5]
        plt.plot(lim, lim, "r--", lw=1)
        plt.xlabel("实测 logBB"); plt.ylabel("预测 logBB")
        plt.title(f"{title}  Test R²={r2_score(yte, p):.3f}")
        plt.tight_layout(); plt.savefig(f"{FIG}/top30_{tag}_scatter.png", dpi=130); plt.close()

    # ---------- 入选特征 + 对比表 ----------
    pd.DataFrame({"feature": selected,
                  "type": ["LIT" if f.startswith(LIT_PREFIX) else "CALC" for f in selected],
                  "source_pool": ["spearman_top30" if f in set(sp_top30) else "LIT_"
                                  for f in selected],
                  "abs_spearman_with_logBB": [round(corr_tgt[f], 4) for f in selected]}).to_csv(
        f"{OUT}/top30_selected_features.csv", index=False)

    comp = pd.DataFrame([
        {"model": "① 每描述符函数公式(可解释, 闭式)", "n_features": len(selected),
         "Test_R2": rows_f[-1]["R2"], "Val_R2": rows_f[1]["R2"], "Train_R2": rows_f[0]["R2"],
         "CV5_R2": round(cv_f.mean(), 4), "MAE": rows_f[-1]["MAE"], "RMSE": rows_f[-1]["RMSE"],
         "closed_form": "是", "interactions": "否"},
        {"model": "② XGBoost(黑箱)", "n_features": len(selected),
         "Test_R2": rows_x[-1]["R2"], "Val_R2": rows_x[1]["R2"], "Train_R2": rows_x[0]["R2"],
         "CV5_R2": round(cv_x.mean(), 4), "MAE": rows_x[-1]["MAE"], "RMSE": rows_x[-1]["RMSE"],
         "closed_form": "否", "interactions": "是(隐式)"},
        {"model": "③ EBM(可解释提升机)", "n_features": len(selected),
         "Test_R2": rows_e[-1]["R2"], "Val_R2": rows_e[1]["R2"], "Train_R2": rows_e[0]["R2"],
         "CV5_R2": round(cv_e.mean(), 4), "MAE": rows_e[-1]["MAE"], "RMSE": rows_e[-1]["RMSE"],
         "closed_form": "形状函数可绘", "interactions": "是(自动, <=10对)"},
    ])
    comp.to_csv(f"{OUT}/top30_comparison.csv", index=False)
    with open(f"{OUT}/top30_comparison.txt", "w", encoding="utf-8") as fh:
        fh.write("Spearman-Top30 混合候选池: 三路模型对比 (同一组 <=10 描述符)\n")
        fh.write("候选池 = spearman top30(计算侧预筛) + 全部 54 LIT_ 权威描述符\n")
        fh.write("=" * 70 + "\n")
        fh.write("入选描述符:\n")
        for i, f in enumerate(selected, 1):
            src = "sp_top30" if f in set(sp_top30) else "LIT_"
            fh.write(f"  {i:2d}. [{'LIT' if f.startswith(LIT_PREFIX) else 'CALC'}] {f}  "
                     f"(来源={src}, |Spearman|={corr_tgt[f]:.3f})\n")
        fh.write("=" * 70 + "\n\n")
        fh.write(comp.to_string(index=False))
        fh.write("\n\n说明:\n")
        fh.write("  - ① 为可发表闭式公式, 每个描述符独立成函数(分段/分类), 无交互项, 可精确复现.\n")
        fh.write("  - ② XGBoost 预测力最高但为黑箱; CV5 为训练集内泛化估计.\n")
        fh.write("  - ③ EBM 可解释且每特征有形状函数图, 通常介于①与②之间.\n")
        fh.write("  - 测试集仅 86 条, Test R2 含小样本方差, 建议结合 CV5 与 val 看待.\n")
    print("\n已保存 top30_comparison.txt/.csv 与全部产出.")


if __name__ == "__main__":
    main()
