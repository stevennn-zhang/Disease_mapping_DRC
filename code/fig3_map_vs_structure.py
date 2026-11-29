"""Figure (map vs structure) in the alternative journal style (see journal_style.py). Same data and S4 bootstrap as fig11_12.py.
Left (a, c): log-likelihood of each population map relative to the best map under S0, and of each structure (with its best map)
relative to S0; median and 90% zone-bootstrap interval; P(best) listed at right. Right (b, d): rank correlation of predicted and
observed cases per zone, by structure; each point is a population map. Rows: 2018-20, 2026.
usage: fig3_map_vs_structure.py ROOT (after e4, e6, e9, e9c) -> figures/fig3_map_vs_structure.png
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import journal_style as js
R = sys.argv[1]; D = os.path.join(R, 'data'); OUT = js.outdir(R); ST = js.MAPSTYLE
SLAB = {'S1': 'S1: power-law kernel', 'S2': 'S2: + size-weighted importations', 'S3': 'S3: + phone mobility', 'S4': 'S4: + gravity–phone mixture'}

E6 = json.load(open(os.path.join(D, 'e6_boot.json')))
rng = np.random.default_rng(2)                  # identical to fig11_12.py
for r_ in ('2018', '2026'):
    Z0, Z4 = (pd.read_csv(os.path.join(D, 'e4', f'zones_{r_}_{s}.csv')) for s in ('S0', 'S4'))
    mp0 = [c[3:] for c in Z0.columns if c.startswith('ll_')]; mp4 = [c[3:] for c in Z4.columns if c.startswith('ll_')]
    b0 = max(mp0, key=lambda m: Z0[f'll_{m}'].sum()); b4 = max(mp4, key=lambda m: Z4[f'll_{m}'].sum()); n_ = len(Z0)
    W = np.stack([np.bincount(rng.integers(0, n_, n_), minlength=n_) for _ in range(2000)]); dd = W @ (Z4[f'll_{b4}'].values - Z0[f'll_{b0}'].values)
    E6[r_]['S4'] = {'_structure_gain': [float(np.median(dd)), float(np.percentile(dd, 5)), float(np.percentile(dd, 95))]}

fig = plt.figure(figsize=(js.WIDTH, 6.2), layout='constrained')
gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1])
letters = iter('abcd')
for row, r in enumerate(('2018', '2026')):
    lab = '2018–20' if r == '2018' else '2026'
    e = E6[r]; S0 = e['S0']
    maps = [m for m in S0 if not m.startswith('_') and m in ST]; best = [m for m in maps if S0[m][0] == 0 and m != 'equal'][0]
    others = sorted([m for m in maps if m not in (best, 'equal')], key=lambda m: -S0[m][0]) + ['equal']
    items = [('map', m) for m in others] + [('struct', s) for s in ('S1', 'S2', 'S3', 'S4')]
    y = np.arange(len(items))[::-1].astype(float); y[len(others):] -= 1.4
    ax = fig.add_subplot(gs[row, 0])
    for yy, (kind, k) in zip(y, items):
        if kind == 'map': med, lo, hi, pf = S0[k]; c, mk = ST[k][1], ST[k][2]
        else: med, lo, hi = e[k]['_structure_gain']; c, mk = 'black', 's'; pf = None
        ax.errorbar(med, yy, xerr=[[med - lo], [hi - med]], fmt=mk, color=c, ms=4, mfc=c if kind == 'map' else 'white',
                    mec='black' if c in (js.OI['yellow'],) else c, elinewidth=0.8, capsize=2, capthick=0.8)
        if pf is not None and k != 'equal':
            ax.text(1.01, yy, f'{pf:.2f}', transform=ax.get_yaxis_transform(), va='center', fontsize=6)
    ax.text(1.01, y[0] + 1.0, 'P(best)', transform=ax.get_yaxis_transform(), va='center', fontsize=6, fontstyle='italic')
    ax.axvline(0, color='black', lw=0.5, ls=(0, (3, 2)))
    ax.axhline(y[len(others) - 1] - 0.75, color='black', lw=0.4)
    ax.set_yticks(y); ax.set_yticklabels([ST[k][0] if kind == 'map' else SLAB[k] for kind, k in items])
    ax.tick_params(axis='y', length=0)
    ax.text(0.01, y[0] + 1.0, f'Population map vs {ST[best][0]} (S0)', transform=ax.get_yaxis_transform(), fontsize=6.5, fontstyle='italic', va='center', bbox=dict(fc='white', ec='none', pad=0.6), zorder=5)
    ax.text(0.01, y[len(others)] + 0.75, 'Model structure vs S0', transform=ax.get_yaxis_transform(), fontsize=6.5, fontstyle='italic', va='center', bbox=dict(fc='white', ec='none', pad=0.6), zorder=5)
    ax.set_ylim(y[-1] - 0.8, y[0] + 1.6)
    ax.set_xlabel('Difference in log-likelihood'); ax.set_title(lab, fontsize=7)
    js.panel(ax, next(letters), x=-0.55)
    ax = fig.add_subplot(gs[row, 1]); SS = ['S0', 'S1', 'S2', 'S3', 'S4']
    for j, s in enumerate(SS):
        z = pd.read_csv(os.path.join(D, 'e4', f'zones_{r}_{s}.csv')); mp_ = [c[3:] for c in z.columns if c.startswith('cT_') and c[3:] in ST]
        rh = {m: spearmanr(z[f'cT_{m}'], z.obsT)[0] for m in mp_}
        ax.plot([j - 0.3, j + 0.3], [np.mean(list(rh.values()))] * 2, color='black', lw=0.8, zorder=1)
        for i, m in enumerate(mp_):
            ax.scatter(j + (i - (len(mp_) - 1) / 2) * 0.07, rh[m], s=12, color=ST[m][1], marker=ST[m][2],
                       edgecolors='black' if m == 'ours_covariates' else 'none', linewidths=0.3, zorder=3)
    ax.set_xticks(range(5)); ax.set_xticklabels(SS); ax.set_xlim(-0.6, 4.6); ax.set_ylim(0.55, 0.8)
    ax.set_xlabel('Model structure'); ax.set_ylabel('Spearman correlation, predicted vs observed cases')
    ax.set_title(lab, fontsize=7); js.panel(ax, next(letters), x=-0.2)
used = [m for m in ST if any(m in E6[r]['S0'] for r in ('2018', '2026'))]
fig.legend(handles=[Line2D([], [], marker=ST[m][2], ls='', color=ST[m][1], mec='black' if m == 'ours_covariates' else ST[m][1], mew=0.3, ms=4.5, label=ST[m][0]) for m in used]
           + [Line2D([], [], marker='s', ls='', mfc='white', mec='black', ms=4.5, label='Model structure')],
           loc='outside lower center', ncol=5, fontsize=6.5, handletextpad=0.3, columnspacing=1.2)
fig.savefig(os.path.join(OUT, 'fig3_map_vs_structure.png')); plt.close(fig)
print('saved figures/fig3_map_vs_structure.png')
