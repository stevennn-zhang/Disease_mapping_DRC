"""Figure 8 (graphs complementing the maps of figures 6-7), from e3_{2018,2026}.csv and the zone population tables.
A  How concentrated the fit differences are: cumulative share of the total |log-likelihood difference vs the best map|
   (averaged over the other maps), zones sorted from largest to smallest.
B  The 10 zones with the largest differences: per-zone log-likelihood of each map minus the best map (one dot per map).
C  Does disagreement in population explain the fit difference? Per zone with cases: log of the zone's population share
   under the map / under the best map (x) vs the zone's log-likelihood difference (y). Each map has its own fitted
   parameters, so not all of y is caused by that zone's population.
usage: figS_where_graphs.py ROOT -> figures/supplementary/figS3_where_maps_matter_graphs.png
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = sys.argv[1]; D = os.path.join(R, 'data'); F = os.path.join(R, 'figures', 'supplementary'); os.makedirs(F, exist_ok=True)
INK, INK2, MUTED, GRID, AXIS, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica Neue', 'Arial', 'DejaVu Sans'], 'font.size': 9,
                     'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': AXIS,
                     'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'figure.dpi': 200})
# fixed colour + marker per map (reference categorical order; colour follows the map in every figure)
STYLE = {'official_2019': ('Official (Ministry of Health)', '#2a78d6', 'o'), 'worldpop_1km_2019': ('WorldPop 1 km', '#eb6834', 's'),
         'worldpop_constrained_2020': ('WorldPop constrained', '#1baf7a', 'D'), 'ghs_pop_2020': ('GHS-POP', '#eda100', '^'),
         'meta_hrsl_2020': ('Meta high-resolution', '#e87ba4', 'v'), 'worldpop_bottomup_2023': ('WorldPop bottom-up', '#008300', 'P'),
         'ours_embeddings': ('Ours: AlphaEarth', '#6250d6', 'X'), 'ours_covariates': ('Ours: buildings + lights', '#e34948', 'h')}
TITLE = {'2018': '2018–20', '2026': '2026'}

def clean(ax, grid='both'):
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0)

R_ = {}
for r, table in (('2018', 'zone_pop.csv'), ('2026', 'zone_pop_2026.csv')):
    e = pd.read_csv(os.path.join(D, f'e3_{r}.csv')); zp = pd.read_csv(os.path.join(D, table)).set_index('ZSCode').loc[e.ZSCode]
    maps = [c[3:] for c in e.columns if c.startswith('ll_') and c != 'll_equal' and c[3:] in STYLE]
    best = max(maps, key=lambda q: e[f'll_{q}'].sum()); others = [q for q in maps if q != best]
    d = pd.DataFrame({q: e[f'll_{q}'] - e[f'll_{best}'] for q in others}); d.index = e.Nom.values
    share = {q: zp[q].values / zp[q].sum() for q in maps}
    x = pd.DataFrame({q: np.log(share[q] / share[best]) for q in others}); x.index = e.Nom.values
    R_[r] = dict(e=e, best=best, others=others, d=d, x=x, cases=e.cases.values)

fig = plt.figure(figsize=(13.5, 8.2), layout='constrained')
gs = fig.add_gridspec(2, 3, width_ratios=[0.9, 1.05, 1.15])

# ---- A: concentration ----
ax = fig.add_subplot(gs[:, 0]); clean(ax)
for r, ls, col in (('2018', '-', INK), ('2026', '--', INK2)):
    m = R_[r]['d'].abs().mean(1).sort_values(ascending=False).values; cum = np.cumsum(m) / m.sum()
    k = np.arange(1, len(cum) + 1); ax.plot(k, cum, ls=ls, color=col, lw=2)
    ax.plot([5], [cum[4]], 'o', color=col, ms=6, mec=SURF, mew=1.5, zorder=5)
    ax.annotate(f'{TITLE[r]}: top 5 zones = {cum[4]:.0%}', (5, cum[4]), xytext=(10, -14 if r == '2026' else 6),
                textcoords='offset points', fontsize=8.5, color=INK)
    ax.annotate(f'{TITLE[r]} outbreak', (k[min(39, len(k) - 1)], cum[min(39, len(k) - 1)]), xytext=(0, 6 if r == '2018' else -14),
                textcoords='offset points', fontsize=8.5, color=INK2, ha='right')
ax.set_xlim(0, 40); ax.set_ylim(0, 1.02); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
ax.set_xlabel('number of zones, largest contribution first'); ax.set_ylabel('share of the total fit difference between maps')
ax.set_title('A   2018 hinges on a few zones; 2026 is spread thin', loc='left', fontsize=10, fontweight='bold')

for row, r in enumerate(('2018', '2026')):
    info = R_[r]; d, x = info['d'], info['x']
    # ---- B: dot plot of the top zones ----
    ax = fig.add_subplot(gs[row, 1]); clean(ax, 'x')
    top = d.abs().mean(1).nlargest(10).index[::-1]
    ax.axvline(0, color=AXIS, lw=1)
    for j, q in enumerate(info['others']):
        lab, c, mk = STYLE[q]
        ax.scatter(d.loc[top, q], np.arange(len(top)) + (j - (len(info['others']) - 1) / 2) * 0.12, s=26, color=c, marker=mk,
                   edgecolors=SURF, linewidths=0.8, zorder=3)
    ax.set_yticks(np.arange(len(top))); ax.set_yticklabels(top, fontsize=8, color=INK)
    ax.set_xlabel(f'log-likelihood in the zone, minus the best map ({STYLE[info["best"]][0]})')
    ax.text(0.02, 0.02, 'fits worse here', transform=ax.transAxes, fontsize=7.5, color=MUTED)
    ax.text(0.98, 0.02, 'fits better here', transform=ax.transAxes, fontsize=7.5, color=MUTED, ha='right')
    ax.set_title(f'{"B" if row == 0 else "D"}   {TITLE[r]}: the 10 zones that matter most', loc='left', fontsize=10, fontweight='bold')
    # ---- C: population disagreement vs fit difference ----
    ax = fig.add_subplot(gs[row, 2]); clean(ax)
    has = info['cases'] > 0; xs, ys = [], []
    ax.axhline(0, color=AXIS, lw=1); ax.axvline(0, color=AXIS, lw=1)
    for q in info['others']:
        lab, c, mk = STYLE[q]
        ax.scatter(x[q].values[has], d[q].values[has], s=22, color=c, marker=mk, edgecolors=SURF, linewidths=0.7, alpha=0.9, zorder=3)
        xs += list(x[q].values[has]); ys += list(d[q].values[has])
    rho, pv = spearmanr(np.abs(xs), np.abs(ys))
    for j, nm in enumerate(d.loc[has].abs().mean(1).nlargest(2).index):
        q = d.loc[nm].abs().idxmax(); ax.annotate(nm, (x.loc[nm, q], d.loc[nm, q]), xytext=(6, 4 if j == 0 else -10), textcoords='offset points', fontsize=7.5, color=INK)
    ax.set_xlabel('zone population share, this map vs the best map (log ratio)'); ax.set_ylabel('log-likelihood difference in the zone')
    ax.text(0.98, 0.97, f'zones with cases: {has.sum()}\nrank correlation of the two sizes\n(|x| vs |y|): {rho:.2f}', transform=ax.transAxes,
            ha='right', va='top', fontsize=7.5, color=INK2)
    ax.set_title(f'{"C" if row == 0 else "E"}   {TITLE[r]}: population difference vs fit difference', loc='left', fontsize=10, fontweight='bold')
    print(f'{r}: best {info["best"]}; top-5 share {np.sort(d.abs().mean(1).values)[::-1][:5].sum() / d.abs().mean(1).sum():.2f}; '
          f'|population ratio| vs |fit difference| Spearman {rho:.2f} (p={pv:.2g}, n={len(xs)})')

used = sorted({q for v in R_.values() for q in v['others']} | {v['best'] for v in R_.values()}, key=list(STYLE).index)
fig.legend(handles=[Line2D([], [], marker=STYLE[q][2], ls='', color=STYLE[q][1], mec=SURF, ms=7, label=STYLE[q][0]) for q in used],
           loc='outside lower center', ncol=len(used), frameon=False, fontsize=8.5)
fig.suptitle('Where the population map matters: a few zones in 2018, many small ones in 2026\n'
             'Same SEIR fits as figure 6; panels B–E compare each map with the best map of that outbreak',
             x=0.005, ha='left', fontsize=11, fontweight='bold')
fig.savefig(os.path.join(F, 'figS3_where_maps_matter_graphs.png')); plt.close(fig)
print('saved figures/supplementary/figS3_where_maps_matter_graphs.png')
