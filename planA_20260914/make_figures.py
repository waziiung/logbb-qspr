import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import matplotlib.patches as mpatches

# ---------- Macaron (马卡龙) pastel palette: soft, fresh, powdery ----------
C_BLUE        = '#8FC1E8'   # 粉蓝 (main data / positive)
C_BLUE_LIGHT  = '#DCEFFB'   # 淡粉蓝 (annotation fill)
C_PINK        = '#EC9DB8'   # 樱粉 (negative / AD boundary)
C_PINK_LIGHT  = '#F8E0E8'   # 淡樱粉 (annotation fill)
C_YELLOW      = '#F4D58A'   # 奶黄 (residual lines / highlight)
C_YELLOW_LIGHT= '#FBF0C9'   # 淡奶黄 (annotation fill)
C_MINT        = '#9FD8BF'   # 薄荷绿 (accent)
C_GREY        = '#C4C9CF'   # 柔灰 (reference / train)
C_DARK_GREY   = '#7A7A7A'   # 柔和深灰 (reference lines)
C_BLACK       = '#4A4A4A'   # 柔和墨色 (text / spines)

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

# ---- Final 10 descriptors (names in train_combined.csv) ----
feats = ['LIT_TPSA','MDEO-11','LIT_SMR_VSA1','BCUTare-1l','LIT_PEOE_VSA8','MATS1se',
         'LIT_SMR_VSA5','LIT_HalogenCount','Xp-0dv','LIT_NumAliphaticCarbocycles']
labels = ['LIT_TPSA','MDEO-11','LIT_SMR_VSA1','BCUTare-1l','LIT_PEOE_VSA8',
          'MATS1se','LIT_SMR_VSA5','LIT_HalogenCount','Xp-0dv',
          'LIT_NumAliphatic\nCarbocycles']   # wrap the longest label

# ============ FIG 2: predicted vs experimental (test set, formula) ============
pred = pd.read_csv(PROJECT_ROOT + '/output/top10_formula_test_predictions.csv')
yt = pred['logBB_true'].values
yp = pred['logBB_pred'].values
r2 = 1 - ((yt-yp)**2).sum()/((yt-yt.mean())**2).sum()
rho,_ = spearmanr(yt, yp)
rmse = np.sqrt(((yt-yp)**2).mean())
mae = np.abs(yt-yp).mean()

fig, ax = plt.subplots(figsize=(4.8, 4.4))
ax.scatter(yt, yp, s=45, c=C_BLUE, alpha=0.75, edgecolors='white', linewidths=0.4, zorder=3)
lim = [min(yt.min(),yp.min())-0.35, max(yt.max(),yp.max())+0.35]
ax.plot(lim, lim, '--', color=C_DARK_GREY, lw=1.1, zorder=2, label='y = x')
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('Experimental logBB')
ax.set_ylabel('Predicted logBB (additive formula)')
# title removed per user request
ax.text(0.04, 0.97, f'R$^2$ = {r2:.3f}\n'
                    f'Spearman ρ = {rho:.3f}\n'
                    f'RMSE = {rmse:.3f}\nMAE = {mae:.3f}',
        transform=ax.transAxes, va='top', ha='left', fontsize=10,
        bbox=dict(boxstyle='round,pad=0.35,rounding_size=0.25',
                  fc=C_BLUE_LIGHT, ec=C_BLUE, lw=1.0))
ax.grid(True, ls=':', lw=0.4, color=C_GREY, alpha=0.35)
ax.legend(loc='lower right', frameon=True, fancybox=True,
          edgecolor=C_GREY, framealpha=0.95, fontsize=9)
for spine in ax.spines.values():
    spine.set_linewidth(0.8)
fig.tight_layout()
fig.savefig(f'{OUT}/Figure_2_Pred_vs_Exp.png', dpi=600, bbox_inches='tight')
print(f'Fig2: R2={r2:.4f} rho={rho:.4f} RMSE={rmse:.4f} MAE={mae:.4f}')
plt.close(fig)

# ============ FIG 3: descriptor importance (|Spearman| on train) ============
tr = pd.read_csv(PROJECT_ROOT + '/output/train_combined.csv', usecols=['logBB']+feats)
sp = {}
for f in feats:
    x = tr[f].fillna(tr[f].median())
    r,_ = spearmanr(x, tr['logBB'])
    sp[f] = r
order = np.argsort([abs(sp[f]) for f in feats])[::-1]
vals = [sp[feats[i]] for i in order]
labs = [labels[feats.index(feats[i])] for i in order]
colors = [C_BLUE if v>0 else C_PINK for v in vals]

fig, ax = plt.subplots(figsize=(8.6, 4.8))
fig.subplots_adjust(left=0.30, right=0.82, top=0.88, bottom=0.12)
ypos = np.arange(len(vals))[::-1]
bars = ax.barh(ypos, vals, color=colors, height=0.62, zorder=3,
               edgecolor='white', linewidth=0.5)
ax.set_yticks(ypos); ax.set_yticklabels(labs, fontsize=9)
plt.setp(ax.get_yticklabels(), ha='right')
ax.axvline(0, color=C_DARK_GREY, lw=0.9, zorder=2)
ax.set_xlabel('Spearman rank correlation with logBB (training set)')
# title removed per user request
# value labels outside bars with adequate padding
for y,v in zip(ypos, vals):
    offset = 0.012 if abs(v) < 0.15 else 0.015
    ax.text(v + (offset if v>=0 else -offset), y, f'{v:+.3f}',
            va='center', ha='left' if v>=0 else 'right', fontsize=9,
            color=C_BLACK, fontweight='normal')
ax.set_xlim(-0.48, 0.48)
ax.grid(True, axis='x', ls=':', lw=0.4, color=C_GREY, alpha=0.35)
ax.legend(handles=[mpatches.Patch(color=C_BLUE, label='positive (↑ BBB)'),
                   mpatches.Patch(color=C_PINK, label='negative (↓ BBB)')],
          loc='lower right', frameon=True, fancybox=True,
          edgecolor=C_GREY, framealpha=0.95, fontsize=9)
for spine in ax.spines.values():
    spine.set_linewidth(0.8)
fig.savefig(f'{OUT}/Figure_3_Descriptor_Importance.png', dpi=600, bbox_inches='tight')
print('Fig3 Spearman (sorted):')
for f,v in zip(labs, vals):
    print(f'  {f}: {v:+.4f}')
plt.close(fig)

# ============ FIG 4: Williams applicability domain (correct leverage via train design matrix) ============
from sklearn.linear_model import RidgeCV
feat_names = ['LIT_TPSA','MDEO-11','LIT_SMR_VSA1','BCUTare-1l','LIT_PEOE_VSA8','MATS1se',
              'LIT_SMR_VSA5','LIT_HalogenCount','Xp-0dv','LIT_NumAliphaticCarbocycles']
tr = pd.read_csv(PROJECT_ROOT + '/output/train_combined.csv', usecols=['logBB']+feat_names)
te = pd.read_csv(PROJECT_ROOT + '/output/test_combined.csv', usecols=['logBB']+feat_names)
Xtr = tr[feat_names].fillna(tr[feat_names].median()).values
ytr = tr['logBB'].values
Xte = te[feat_names].fillna(te[feat_names].median()).values
yte = te['logBB'].values
# RidgeCV fit (matches paper formula)
model = RidgeCV(alphas=np.logspace(-3,3,100)).fit(Xtr, ytr)
# design matrix with intercept
Xa = np.hstack([np.ones((Xtr.shape[0],1)), Xtr])
Xt = np.hstack([np.ones((Xte.shape[0],1)), Xte])
XtX_inv = np.linalg.inv(Xa.T @ Xa)
h_train = np.einsum('ij,jk,ik->i', Xa, XtX_inv, Xa)   # diag of hat matrix (train)
h_test  = np.einsum('ij,jk,ik->i', Xt, XtX_inv, Xt)   # test leverage via train design matrix
p = len(feat_names)
n = Xtr.shape[0]
s = np.sqrt(((ytr - model.predict(Xtr))**2).sum()/(n - p - 1))
e_train = ytr - model.predict(Xtr)
e_test  = yte - model.predict(Xte)
sr_train = e_train / (s*np.sqrt(1 - h_train))
sr_test  = e_test  / (s*np.sqrt(1 - h_test))
hstar = 3*(p+1)/n   # Williams warning leverage (intercept-inclusive design matrix)

fig, ax = plt.subplots(figsize=(5.8, 4.6))
ax.scatter(h_train, sr_train, s=22, marker='o', c=C_GREY, alpha=0.65,
           edgecolors='white', linewidths=0.3, label=f'train (n={n})', zorder=3)
ax.scatter(h_test,  sr_test,  s=45, marker='D', c=C_BLUE, alpha=0.85,
           edgecolors='white', linewidths=0.4, label=f'test (n={len(yte)})', zorder=3)
ax.axvline(hstar, color=C_PINK, ls='--', lw=1.2, zorder=2,
           label=f'AD boundary h* = {hstar:.4f}')
ax.axhline(3, color=C_YELLOW, ls=':', lw=1.0, zorder=2)
ax.axhline(-3, color=C_YELLOW, ls=':', lw=1.0, zorder=2)
ax.set_xlabel('Leverage h')
ax.set_ylabel('Standardized residual')
# title removed per user request
ax.set_xlim(left=0)
ax.legend(loc='upper right', frameon=True, fancybox=True,
          edgecolor=C_GREY, framealpha=0.95, fontsize=9)
ax.grid(True, ls=':', lw=0.4, color=C_GREY, alpha=0.35)
test_out = int((h_test > hstar).sum())
test_n = len(yte)
ax.text(0.04, 0.04, f'test out of AD: {test_out}/{test_n} ({test_out/test_n*100:.1f}%)',
        transform=ax.transAxes, va='bottom', ha='left', fontsize=9,
        bbox=dict(boxstyle='round,pad=0.35,rounding_size=0.25',
                  fc=C_YELLOW_LIGHT, ec=C_YELLOW, lw=1.0))
for spine in ax.spines.values():
    spine.set_linewidth(0.8)
fig.tight_layout()
fig.savefig(f'{OUT}/Figure_4_Williams_AD.png', dpi=600, bbox_inches='tight')
print(f'Fig4: h*={hstar:.4f}, test outside AD (leverage>h*) = {test_out}/{test_n}')
plt.close(fig)
print('ALL FIGURES DONE')
