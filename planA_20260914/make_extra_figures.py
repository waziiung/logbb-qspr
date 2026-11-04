import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# -*- coding: utf-8 -*-
"""
生成 logBB QSPR 论文补充图（与 make_figures.py 风格统一）。
输出：planA_20260914/Figure_5~9.png（600 dpi）
"""
import re, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.patches as mpatches

# ---------- Macaron (马卡龙) pastel palette ----------
C_BLUE        = '#8FC1E8'
C_BLUE_LIGHT  = '#DCEFFB'
C_PINK        = '#EC9DB8'
C_PINK_LIGHT  = '#F8E0E8'
C_YELLOW      = '#F4D58A'
C_YELLOW_LIGHT= '#FBF0C9'
C_MINT        = '#9FD8BF'
C_GREY        = '#C4C9CF'
C_DARK_GREY   = '#7A7A7A'
C_BLACK       = '#4A4A4A'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'axes.edgecolor': C_DARK_GREY,
    'axes.labelcolor': C_BLACK,
    'xtick.color': C_BLACK,
    'ytick.color': C_BLACK,
    'text.color': C_BLACK,
    'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic',
    'figure.dpi': 600,
})

OUT = os.path.dirname(os.path.abspath(__file__))

# ---- Final 10 descriptors ----
feats = ['LIT_TPSA','MDEO-11','LIT_SMR_VSA1','BCUTare-1l','LIT_PEOE_VSA8','MATS1se',
         'LIT_SMR_VSA5','LIT_HalogenCount','Xp-0dv','LIT_NumAliphaticCarbocycles']
labels = ['LIT_TPSA','MDEO-11','LIT_SMR_VSA1','BCUTare-1l','LIT_PEOE_VSA8','MATS1se',
          'LIT_SMR_VSA5','LIT_HalogenCount','Xp-0dv','LIT_NumAliphatic\nCarbocycles']
feat_label = dict(zip(feats, labels))


def model_stats(yt, yp):
    r2 = r2_score(yt, yp)
    rho = spearmanr(yt, yp)[0]
    rmse = np.sqrt(mean_squared_error(yt, yp))
    mae = mean_absolute_error(yt, yp)
    return r2, rho, rmse, mae


def save(fig, name):
    path = f'{OUT}/{name}'
    fig.savefig(path, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f'SAVED: {path}')


# ============ FIG 5: three models side-by-side scatter ============
def fig5_three_models():
    models = [
        ('formula', 'Additive formula'),
        ('xgboost', 'XGBoost'),
        ('ebm', 'EBM'),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.5))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.83, bottom=0.14, wspace=0.22)

    for ax, (tag, title) in zip(axes, models):
        pred = pd.read_csv(f'{PROJECT_ROOT}/output/top10_{tag}_test_predictions.csv')
        yt = pred['logBB_true'].values
        yp = pred['logBB_pred'].values
        r2, rho, rmse, mae = model_stats(yt, yp)

        ax.scatter(yt, yp, s=55, c=C_BLUE, alpha=0.75,
                   edgecolors='white', linewidths=0.45, zorder=3)
        lim = [min(yt.min(), yp.min()) - 0.4, max(yt.max(), yp.max()) + 0.4]
        ax.plot(lim, lim, '--', color=C_DARK_GREY, lw=1.1, zorder=2, label='y = x')
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel('Experimental logBB')
        ax.set_ylabel('Predicted logBB')
        ax.set_title(f'{title}')
        ax.text(0.04, 0.97, f'R$^2$ = {r2:.3f}\n'
                             f'Spearman ρ = {rho:.3f}\n'
                             f'RMSE = {rmse:.3f}\nMAE = {mae:.3f}',
                transform=ax.transAxes, va='top', ha='left', fontsize=9,
                bbox=dict(boxstyle='round,pad=0.35,rounding_size=0.25',
                          fc=C_BLUE_LIGHT, ec=C_BLUE, lw=1.0))
        ax.grid(True, ls=':', lw=0.4, color=C_GREY, alpha=0.35)
        ax.legend(loc='lower right', frameon=True, fancybox=True,
                  edgecolor=C_GREY, framealpha=0.95, fontsize=9)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    # top title removed per user request
    save(fig, 'Figure_5_Three_Models_Scatter.png')


# ============ FIG 6: SHAP summary (XGBoost) ============
def fig6_shap():
    df = pd.read_csv(PROJECT_ROOT + '/output/top10_xgboost_shap.csv')
    df['plot_label'] = df['feature'].map(feat_label).fillna(df['feature'])
    df = df.sort_values('mean_abs_shap', ascending=True)
    vals = df['mean_abs_shap'].values
    labs = df['plot_label'].values

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    fig.subplots_adjust(left=0.30, right=0.82, top=0.88, bottom=0.12)
    ypos = np.arange(len(vals))
    ax.barh(ypos, vals, color=C_BLUE, height=0.62, edgecolor='white', linewidth=0.5)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labs, fontsize=9)
    plt.setp(ax.get_yticklabels(), ha='right')
    ax.set_xlabel('Mean |SHAP| value (XGBoost, test set)')
    # title removed per user request
    for y, v in zip(ypos, vals):
        ax.text(v + 0.015, y, f'{v:.3f}', va='center', ha='left', fontsize=9, color=C_BLACK)
    ax.set_xlim(0, vals.max() * 1.18)
    ax.grid(True, axis='x', ls=':', lw=0.4, color=C_GREY, alpha=0.35)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    save(fig, 'Figure_6_SHAP_Summary.png')


# ============ FIG 7: descriptor distributions (train vs test) ============
# ============ FIG 7: descriptor distributions (train vs test) ============
# ============ FIG 7: descriptor distributions (train vs test) ============
def fig7_descriptor_distributions():
    tr = pd.read_csv(PROJECT_ROOT + '/output/train_combined.csv', usecols=feats)
    te = pd.read_csv(PROJECT_ROOT + '/output/test_combined.csv', usecols=feats)

    fig, axes = plt.subplots(2, 5, figsize=(14.0, 5.8))
    axes = axes.flatten()
    fig.subplots_adjust(left=0.06, right=0.985, top=0.86, bottom=0.10,
                        hspace=0.62, wspace=0.34)

    for idx, f in enumerate(feats):
        ax = axes[idx]
        xtr = tr[f].dropna().values
        xte = te[f].dropna().values
        ax.hist(xtr, bins=18, density=True, alpha=0.60, color=C_GREY,
                edgecolor='white', linewidth=0.3, label='Train')
        ax.hist(xte, bins=18, density=True, alpha=0.60, color=C_BLUE,
                edgecolor='white', linewidth=0.3, label='Test')
        ax.set_title(feat_label[f], fontsize=9, pad=5)
        ax.set_ylabel('Density', fontsize=8)
        ax.tick_params(axis='both', labelsize=7.5)
        ax.grid(True, ls=':', lw=0.35, color=C_GREY, alpha=0.30)
        for spine in ax.spines.values():
            spine.set_linewidth(0.7)
        if idx == 0:
            ax.legend(loc='upper right', frameon=True, fancybox=True,
                      edgecolor=C_GREY, framealpha=0.95, fontsize=7.5)

    # top title removed per user request
    save(fig, 'Figure_7_Descriptor_Distributions.png')



# ============ FIG 8: Y-randomization & Bootstrap summary ============
# ============ FIG 8: Y-randomization & Bootstrap summary ============
# ============ FIG 8: Y-randomization & Bootstrap summary ============
# ============ FIG 8: Y-randomization & Bootstrap summary ============
# ============ FIG 8: Y-randomization & Bootstrap summary ============
def fig8_yrand_bootstrap():
    yrand = pd.read_csv(PROJECT_ROOT + '/planA_20260914/validation_final10/yrandom_final10.csv')
    boot = pd.read_csv(PROJECT_ROOT + '/planA_20260914/validation_final10/bootstrap_final10.csv')

    real = {}
    for tag in ['formula', 'xgboost', 'ebm']:
        df = pd.read_csv(f'{PROJECT_ROOT}/output/top10_{tag}_test_predictions.csv')
        real[tag] = r2_score(df['logBB_true'], df['logBB_pred'])

    order = ['formula', 'xgboost', 'ebm']
    nice = {'formula': 'Additive\nformula', 'xgboost': 'XGBoost', 'ebm': 'EBM'}
    x = np.arange(len(order))
    width = 0.28

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.9))
    fig.subplots_adjust(left=0.09, right=0.96, top=0.85, bottom=0.18, wspace=0.32)

    # --- Y-randomization ---
    ax = axes[0]
    y_mean = [yrand.set_index('model').loc[m, 'yr_mean'] for m in order]
    y_max  = [yrand.set_index('model').loc[m, 'yr_max'] for m in order]
    ax.bar(x - width/2, y_mean, width, label='Y-rand mean', color=C_GREY,
           edgecolor='white', linewidth=0.5)
    ax.bar(x + width/2, y_max,  width, label='Y-rand max',  color=C_PINK,
           edgecolor='white', linewidth=0.5)
    ax.axhline(0, color=C_DARK_GREY, lw=0.9, ls='-')
    ytop = max(max(y_max), max(real.values())) + 0.13
    ybot = min(min(y_mean), min(y_max), 0) - 0.05
    ax.set_ylim(ybot, ytop)
    for i, m in enumerate(order):
        ax.hlines(real[m], x[i]-0.45, x[i]+0.45, colors=C_BLUE, linestyles='--',
                  lw=1.5, zorder=2)
        ax.text(x[i]+0.48, real[m], f'R\u00b2={real[m]:.3f}', ha='left', va='center',
                fontsize=8, color=C_BLUE, zorder=5)
    ax.set_xticks(x); ax.set_xticklabels([nice[m] for m in order])
    ax.set_xlim(-0.70, 2.95)
    ax.set_ylabel('R\u00b2 on shuffled labels')
    ax.set_title('Y-randomization')
    ax.legend(loc='upper right', frameon=True, fancybox=True, edgecolor=C_GREY,
              fontsize=8.5)
    ax.grid(True, axis='y', ls=':', lw=0.4, color=C_GREY, alpha=0.35)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    # --- Bootstrap ---
    ax = axes[1]
    boot_idx = boot.set_index('model')
    bs_mean = [boot_idx.loc[m, 'bs_mean'] for m in order]
    bs_low  = [boot_idx.loc[m, 'bs_low']  for m in order]
    bs_high = [boot_idx.loc[m, 'bs_high'] for m in order]
    err_low  = [m - l for m, l in zip(bs_mean, bs_low)]
    err_high = [h - m for m, h in zip(bs_mean, bs_high)]
    ax.bar(x, bs_mean, width*1.6, color=C_MINT, edgecolor='white', linewidth=0.5,
           yerr=[err_low, err_high], capsize=4,
           error_kw={'color': C_DARK_GREY, 'lw': 1.0}, zorder=2,
           label='Bootstrap mean (95% CI)')
    for i, m in enumerate(order):
        ax.hlines(real[m], x[i]-0.45, x[i]+0.45, colors=C_BLUE, linestyles='--',
                  lw=1.5, zorder=3, label='Real test R\u00b2' if i == 0 else None)
        ax.text(x[i]+0.48, real[m], f'R\u00b2={real[m]:.3f}', ha='left', va='center',
                fontsize=8, color=C_BLUE, zorder=5)
    ax.set_xticks(x); ax.set_xticklabels([nice[m] for m in order])
    ax.set_xlim(-0.70, 2.95)
    ax.set_ylabel('R\u00b2 (bootstrap 95% CI)')
    ax.set_title('Bootstrap confidence intervals')
    ax.set_ylim(0, max(bs_high)*1.14)
    ax.legend(loc='upper right', frameon=True, fancybox=True, edgecolor=C_GREY,
              fontsize=8.5)
    ax.grid(True, axis='y', ls=':', lw=0.4, color=C_GREY, alpha=0.35)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    # top title removed per user request
    save(fig, 'Figure_8_Yrand_Bootstrap_Summary.png')



# ============ FIG 9: piecewise weight functions ============
def parse_bin(s):
    """解析 bin_or_level 字符串，返回 (kind, lo, hi) 或 (kind, level)"""
    if 'NaN' in s:
        return 'nan', np.nan, np.nan
    m = re.match(r'\s*([0-9.eE+-]+)\s*<\s*x\s*<=\s*([0-9.eE+-]+)\s*', s)
    if m:
        return 'cont', float(m.group(1)), float(m.group(2))
    m = re.match(r'\s*x\s*=\s*([0-9.eE+-]+)\s*', s)
    if m:
        return 'cat', float(m.group(1)), np.nan
    return 'unknown', np.nan, np.nan


def fig9_piecewise_weights():
    df = pd.read_csv(PROJECT_ROOT + '/output/top10_formula.csv')
    # order matches feats
    fig, axes = plt.subplots(2, 5, figsize=(14.0, 6.5))
    axes = axes.flatten()
    fig.subplots_adjust(left=0.06, right=0.96, top=0.90, bottom=0.10, hspace=0.45, wspace=0.30)

    for idx, f in enumerate(feats):
        ax = axes[idx]
        sub = df[df['feature'] == f].copy()
        sub['parsed'] = sub['bin_or_level'].apply(parse_bin)
        cont = sub[sub['parsed'].apply(lambda x: x[0]) == 'cont'].copy()
        cat  = sub[sub['parsed'].apply(lambda x: x[0]) == 'cat'].copy()
        nanw = sub[sub['parsed'].apply(lambda x: x[0]) == 'nan']['weight'].values

        if len(cont):
            cont['lo'] = cont['parsed'].apply(lambda x: x[1])
            cont['hi'] = cont['parsed'].apply(lambda x: x[2])
            cont = cont.sort_values('lo')
            xs = []
            ys = []
            for _, row in cont.iterrows():
                xs.extend([row['lo'], row['hi']])
                ys.extend([row['weight'], row['weight']])
            ax.plot(xs, ys, color=C_BLUE, lw=2.0, zorder=3)
            ax.fill_between(xs, ys, 0, where=[(y >= 0) for y in ys],
                            color=C_BLUE, alpha=0.25, step='pre' if len(xs)>2 else None)
            ax.fill_between(xs, ys, 0, where=[(y < 0) for y in ys],
                            color=C_PINK, alpha=0.25, step='pre' if len(xs)>2 else None)
            ax.axhline(0, color=C_DARK_GREY, lw=0.9, ls='-', zorder=2)

        if len(cat):
            levels = cat['parsed'].apply(lambda x: x[1]).values
            weights = cat['weight'].values
            cols = [C_BLUE if w >= 0 else C_PINK for w in weights]
            ax.bar(levels, weights, color=cols, alpha=0.75, edgecolor='white', linewidth=0.5, zorder=3)
            ax.axhline(0, color=C_DARK_GREY, lw=0.9, ls='-', zorder=2)

        if len(nanw):
            # tiny annotation for missing bin
            ax.text(0.97, 0.97, f'NaN w={nanw[0]:+.3f}', transform=ax.transAxes,
                    ha='right', va='top', fontsize=7, color=C_DARK_GREY,
                    bbox=dict(boxstyle='round,pad=0.2', fc=C_YELLOW_LIGHT, ec=C_YELLOW, lw=0.6))

        ax.set_title(feat_label[f], fontsize=10)
        ax.set_ylabel('Weight')
        ax.set_xlabel('Descriptor value')
        ax.grid(True, ls=':', lw=0.35, color=C_GREY, alpha=0.3)
        for spine in ax.spines.values():
            spine.set_linewidth(0.7)

    # top title removed per user request
    save(fig, 'Figure_9_Piecewise_Weight_Functions.png')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    fig5_three_models()
    fig6_shap()
    fig7_descriptor_distributions()
    fig8_yrand_bootstrap()
    fig9_piecewise_weights()
    print('ALL EXTRA FIGURES DONE')
