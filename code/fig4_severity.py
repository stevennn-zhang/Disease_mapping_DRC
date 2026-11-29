"""Severity figure (paper Fig. 4, fig9_severity.py) in the alternative journal style (see journal_style.py). Same data (e3_{r}.csv:
each map's fitted SEIR model, structure S0, 300 simulations from the first 14 days, no background importations; median simulated
reported cases per zone). Rows: 2018-20, 2026. a, d: observed vs predicted cases per zone (log1p axes; solid line = equality,
dotted = 3-fold error). b, e: the 12 hardest-hit zones, predicted by each map (symbols) and observed (black bar). c, f: Spearman
correlation of predicted and observed cases per zone for each map, first 120 days (open) and whole outbreak (filled).
usage: fig4_severity.py ROOT -> figures/fig4_severity.png
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import journal_style as js
R = sys.argv[1]; D = os.path.join(R, 'data'); OUT = js.outdir(R)
ST = {k: v for k, v in js.MAPSTYLE.items() if k != 'equal'}
L1 = lambda v: np.log10(np.asarray(v, float) + 1)
EDGE = lambda q: 'black' if q == 'ours_covariates' else 'none'

def logticks(ax, axis, top):
    t = [v for v in (0, 1, 10, 100, 1000) if v <= top * 1.5]
    (ax.set_xticks if axis == 'x' else ax.set_yticks)(L1(t)); (ax.set_xticklabels if axis == 'x' else ax.set_yticklabels)([str(v) for v in t])

fig = plt.figure(figsize=(js.WIDTH, 5.4), layout='constrained')
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1.15, 0.95])
letters = iter('abcdef'); used = []
for row, r in enumerate(('2018', '2026')):
    lab = '2018–20' if r == '2018' else '2026'
    e = pd.read_csv(os.path.join(D, f'e3_{r}.csv')); maps = [c[3:] for c in e.columns if c.startswith('cT_') and c[3:] in ST]
    used += [q for q in maps if q not in used]
    ax = fig.add_subplot(gs[row, 0])
    top = max(e.obsT.max(), max(e[f'cT_{q}'].max() for q in maps)); m_ = (e.obsT >= 1) | (e[[f'cT_{q}' for q in maps]].max(1) >= 1)
    xx = np.linspace(0, L1(top), 60); ax.plot(xx, xx, color='black', lw=0.6)
    for f_ in (3, 1 / 3): ax.plot(xx, L1(np.clip((10 ** xx - 1) * f_, 0, None)), color=js.OI['gray'], lw=0.6, ls=(0, (1, 1.5)))
    for q in maps:
        ax.scatter(L1(e.obsT[m_]), L1(e[f'cT_{q}'][m_]), s=7, color=ST[q][1], marker=ST[q][2], edgecolors=EDGE(q), linewidths=0.25, alpha=0.85, zorder=3)
    logticks(ax, 'x', top); logticks(ax, 'y', top); ax.set_xlim(-0.1, L1(top) * 1.03); ax.set_ylim(-0.1, L1(top) * 1.03)
    ax.set_xlabel('Observed cases'); ax.set_ylabel('Predicted cases'); ax.set_title(lab, fontsize=7); js.panel(ax, next(letters), x=-0.25)
    ax = fig.add_subplot(gs[row, 1])
    z = e.nlargest(12, 'obsT').iloc[::-1].reset_index(drop=True)
    for i, rr in z.iterrows():
        for j, q in enumerate(maps):
            ax.scatter(L1(rr[f'cT_{q}']), i + (j - (len(maps) - 1) / 2) * 0.08, s=8, color=ST[q][1], marker=ST[q][2], edgecolors=EDGE(q), linewidths=0.25, zorder=3)
        ax.plot([L1(rr.obsT)] * 2, [i - 0.38, i + 0.38], color='black', lw=1.4, zorder=4)
    ax.set_yticks(range(len(z))); ax.set_yticklabels(z.Nom); ax.tick_params(axis='y', length=0); ax.set_ylim(-0.6, len(z) - 0.4)
    logticks(ax, 'x', max(z.obsT.max(), z[[f'cT_{q}' for q in maps]].max().max())); ax.set_xlabel('Reported cases')
    ax.set_title(lab, fontsize=7); js.panel(ax, next(letters), x=-0.36)
    ax = fig.add_subplot(gs[row, 2])
    for j, q in enumerate(maps[::-1]):
        rh = [spearmanr(e[f'c{l}_{q}'], e[f'obs{l}'])[0] for l in ('H', 'T')]
        ax.plot(rh, [j, j], color=ST[q][1] if q != 'ours_covariates' else '#B8A200', lw=0.7, zorder=1)
        ax.scatter(rh[0], j, s=14, facecolors='white', edgecolors=ST[q][1] if q != 'ours_covariates' else 'black', linewidths=0.8, marker=ST[q][2], zorder=3)
        ax.scatter(rh[1], j, s=16, color=ST[q][1], marker=ST[q][2], edgecolors=EDGE(q), linewidths=0.3, zorder=3)
    ax.set_yticks(range(len(maps))); ax.set_yticklabels([ST[q][0] for q in maps[::-1]]); ax.tick_params(axis='y', length=0)
    ax.set_xlim(0.5, 1.0); ax.set_ylim(-0.6, len(maps) - 0.4); ax.set_xlabel('Spearman correlation')
    ax.set_title(lab, fontsize=7); js.panel(ax, next(letters), x=-0.78)
h = [Line2D([], [], marker=ST[q][2], ls='', color=ST[q][1], mec=EDGE(q) if q == 'ours_covariates' else ST[q][1], mew=0.3, ms=4, label=ST[q][0]) for q in used]
h += [Line2D([], [], color='black', lw=1.4, label='Observed'),
      Line2D([], [], marker='o', ls='', mfc='white', mec='#555555', ms=4, label='First 120 days'),
      Line2D([], [], marker='o', ls='', color='#555555', ms=4, label='Whole outbreak')]
fig.legend(handles=h, loc='outside lower center', ncol=6, fontsize=6.5, handletextpad=0.3, columnspacing=1.0)
fig.savefig(os.path.join(OUT, 'fig4_severity.png')); plt.close(fig)
print('saved figures/fig4_severity.png')
