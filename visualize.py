"""
可视化：SHAP 图、实验 vs 预测散点图、Williams plot、Y-randomization 直方图
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 非交互后端
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import shap

from config import FIGURE_DIR

# 中文字体
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_style("whitegrid")

os.makedirs(FIGURE_DIR, exist_ok=True)


def _save(fig, name):
    path = os.path.join(FIGURE_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  [保存] {path}")
    plt.close(fig)


# ============================================================
# 1. SHAP 特征重要性 (bar)
# ============================================================
def plot_shap_importance(shap_values, X, feature_names, top_n=20):
    """SHAP 重要性条形图"""
    fig, ax = plt.subplots(figsize=(8, 7))
    shap.summary_plot(shap_values, X, feature_names=feature_names,
                      plot_type="bar", max_display=top_n, show=False)
    ax.set_title("SHAP Feature Importance", fontsize=14, fontweight="bold")
    _save(fig, "shap_importance.png")


# ============================================================
# 2. SHAP 摘要图 (beeswarm)
# ============================================================
def plot_shap_summary(shap_values, X, feature_names, top_n=20):
    """SHAP beeswarm 图"""
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(shap_values, X, feature_names=feature_names,
                      max_display=top_n, show=False)
    ax.set_title("SHAP Summary (Beeswarm)", fontsize=14, fontweight="bold")
    _save(fig, "shap_summary.png")


# ============================================================
# 3. 实验值 vs 预测值散点图
# ============================================================
def plot_predicted_vs_experimental(y_train, pred_train, y_val, pred_val,
                                   y_test, pred_test, model_name="XGBoost"):
    """实验值 vs 预测值散点（训练/验证/测试三种颜色）"""
    fig, ax = plt.subplots(figsize=(7, 7))

    all_y = np.concatenate([y_train, y_val, y_test])
    y_min, y_max = all_y.min() - 0.3, all_y.max() + 0.3

    ax.plot([y_min, y_max], [y_min, y_max], "k--", linewidth=1, alpha=0.5,
            label="y = x")

    for ds, yt, yp, c, m in [
        ("Train", y_train, pred_train, "#4C72B0", "o"),
        ("Val",   y_val,   pred_val,   "#DD8452", "s"),
        ("Test",  y_test,  pred_test,  "#55A868", "D"),
    ]:
        ax.scatter(yt, yp, c=c, marker=m, alpha=0.7, edgecolors="white",
                   linewidth=0.5, s=50, label=ds, zorder=3)

        from sklearn.metrics import r2_score
        r2 = r2_score(yt, yp)
        ax.text(0.05, 0.92 - 0.07 * ["Train", "Val", "Test"].index(ds),
                f"{ds} R² = {r2:.3f}", transform=ax.transAxes,
                fontsize=9, color=c, fontweight="bold")

    ax.set_xlabel("Experimental logBB", fontsize=12)
    ax.set_ylabel("Predicted logBB", fontsize=12)
    ax.set_title(f"{model_name} — Predicted vs Experimental", fontsize=14,
                 fontweight="bold")
    ax.legend(loc="lower right")
    ax.set_xlim(y_min, y_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal")

    _save(fig, f"pred_vs_exp_{model_name}.png")


# ============================================================
# 4. Williams Plot
# ============================================================
def plot_williams(df_williams):
    """Williams plot: 标准化残差 vs 杠杆值"""
    fig, ax = plt.subplots(figsize=(8, 7))

    h_star = df_williams["h_star"].iloc[0]

    # train 和 test 分开画
    for ds, c, m in [("train", "#4C72B0", "o"), ("test", "#55A868", "D")]:
        sub = df_williams[df_williams["dataset"] == ds]
        ax.scatter(sub["leverage"], sub["std_residual"], c=c, marker=m,
                   alpha=0.7, edgecolors="white", linewidth=0.5, s=45,
                   label=ds, zorder=3)

    # 阈值线
    ax.axhline(y=3, color="red", linestyle="--", alpha=0.6, linewidth=1, label="|Std Resid| = 3")
    ax.axhline(y=-3, color="red", linestyle="--", alpha=0.6, linewidth=1)
    ax.axvline(x=h_star, color="orange", linestyle="--", alpha=0.6, linewidth=1,
               label=f"h* = {h_star:.3f}")

    ax.set_xlabel("Leverage (h)", fontsize=12)
    ax.set_ylabel("Standardized Residual", fontsize=12)
    ax.set_title("Williams Plot (Applicability Domain)", fontsize=14,
                 fontweight="bold")
    ax.legend(loc="upper right")

    _save(fig, "williams_plot.png")


# ============================================================
# 5. Y-randomization 直方图
# ============================================================
def plot_y_randomization(df_yr, orig_r2):
    """Y-randomization 分布 + 原始 R² 标记"""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(df_yr["r2_shuffled"], bins=30, color="#7FB3D8", edgecolor="white",
            alpha=0.8, label="Y-randomized R²")
    ax.axvline(x=orig_r2, color="#C0392B", linestyle="--", linewidth=2.5,
               label=f"Original R² = {orig_r2:.3f}")

    # 均值线
    mean_shuff = df_yr["r2_shuffled"].mean()
    ax.axvline(x=mean_shuff, color="#F39C12", linestyle=":", linewidth=2,
               label=f"Mean shuffled R² = {mean_shuff:.3f}")

    ax.set_xlabel("R²", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title("Y-Randomization Test", fontsize=14, fontweight="bold")
    ax.legend(loc="upper left")

    _save(fig, "y_randomization.png")


# ============================================================
# 6. 残差分布
# ============================================================
def plot_residuals(y_true, y_pred, dataset_name="test"):
    """残差 vs 预测值 + QQ plot"""
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 残差 vs 预测
    axes[0].scatter(y_pred, residuals, c="#4C72B0", alpha=0.7, edgecolors="white", s=50)
    axes[0].axhline(y=0, color="red", linestyle="--", linewidth=1, alpha=0.6)
    axes[0].set_xlabel("Predicted logBB", fontsize=11)
    axes[0].set_ylabel("Residual", fontsize=11)
    axes[0].set_title(f"Residuals vs Predicted ({dataset_name})", fontsize=12,
                      fontweight="bold")

    # QQ plot
    from scipy import stats as sp_stats
    sp_stats.probplot(residuals, dist="norm", plot=axes[1])
    axes[1].get_lines()[0].set_markerfacecolor("#4C72B0")
    axes[1].get_lines()[0].set_markeredgecolor("white")
    axes[1].get_lines()[0].set_alpha(0.7)
    axes[1].set_title("Q-Q Plot", fontsize=12, fontweight="bold")

    fig.tight_layout()
    _save(fig, f"residuals_{dataset_name}.png")


# ============================================================
# 7. Bootstrap R² 分布
# ============================================================
def plot_bootstrap_dist(df_bs):
    """Bootstrap R² 分布直方图"""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(df_bs["r2"], bins=30, color="#55A868", edgecolor="white",
            alpha=0.8)
    mean_r2 = df_bs["r2"].mean()
    ci = np.percentile(df_bs["r2"], [2.5, 97.5])
    ax.axvline(x=mean_r2, color="#C0392B", linestyle="--", linewidth=2,
               label=f"Mean R² = {mean_r2:.3f}")
    ax.axvline(x=ci[0], color="#F39C12", linestyle=":", linewidth=1.5,
               label=f"95%CI = [{ci[0]:.3f}, {ci[1]:.3f}]")
    ax.axvline(x=ci[1], color="#F39C12", linestyle=":", linewidth=1.5)

    ax.set_xlabel("R²", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title("Bootstrap R² Distribution", fontsize=14, fontweight="bold")
    ax.legend(loc="upper left")

    _save(fig, "bootstrap_r2.png")


# ============================================================
# 批量出图
# ============================================================
def generate_all_figures(y_train, pred_train, y_val, pred_val,
                         y_test, pred_test,
                         shap_values, X_for_shap, feature_names,
                         df_williams, df_y_random, orig_r2,
                         df_bootstrap, model_name="XGBoost"):
    """一键生成所有论文用图"""

    logger_ = __import__("utils", fromlist=["logger"]).logger
    logger_.info("开始生成图表...")

    # 选择 top_n 个 SHAP 特征用于摘要图（避免太挤）
    top_feats = min(20, len(feature_names))

    plot_shap_importance(shap_values, X_for_shap, feature_names, top_n=top_feats)
    plot_shap_summary(shap_values, X_for_shap, feature_names, top_n=top_feats)
    plot_predicted_vs_experimental(y_train, pred_train, y_val, pred_val,
                                   y_test, pred_test, model_name)
    plot_williams(df_williams)
    plot_y_randomization(df_y_random, orig_r2)
    plot_bootstrap_dist(df_bootstrap)
    plot_residuals(y_test, pred_test, "test")

    logger_.info(f"所有图表已保存到 {FIGURE_DIR}/")


if __name__ == "__main__":
    print("请通过 main.py 调用可视化，不单独运行。")
