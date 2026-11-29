"""Feature-space coverage figure (paper Fig. 7, aef_umap.py) in the alternative journal style (see journal_style.py), plotted from
the embeddings saved by aef_umap.py (data/aef/umap_embeddings.npz; run that first). Rows: AlphaEarth features only; AlphaEarth +
building/night-light covariates. Columns: unit-level UMAP colored by country/region; the same colored by population density
(log10 people per km2; DRC zones from the WorldPop bottom-up map, outlined); pixel-level UMAP (15,000 pixels per group).
usage: fig6_feature_coverage.py ROOT -> figures/fig6_feature_coverage.png
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import journal_style as js
R = sys.argv[1]; D = os.path.join(R, 'data'); OUT = js.outdir(R); OI = js.OI
Z = np.load(os.path.join(D, 'aef', 'umap_embeddings.npz'), allow_pickle=True)   # own output of aef_umap.py (older runs stored labels as objects)
GROUPS = ['Rwanda', 'Burundi', 'Uganda', 'DRC east (Kivu, Ituri)', 'DRC north (Tshopo, Uele, Ubangi)']
GLAB = ['Rwanda', 'Burundi', 'Uganda', 'DRC east', 'DRC north']
GC = dict(zip(GROUPS, [OI['blue'], OI['green'], OI['orange'], OI['vermilion'], OI['purple']]))
gu, train, logd, u = Z['groups_unit'], Z['train'], Z['logdens'], Z['u']

fig = plt.figure(figsize=(js.WIDTH, 4.6), layout='constrained')
gs = fig.add_gridspec(2, 3)
letters = iter('abcdef')
for row in range(2):
    um_u, ok, um_p, pix = Z[f'um_u{row}'], Z[f'ok{row}'], Z[f'um_p{row}'], Z[f'pix{row}']
    name = str(Z[f'name{row}']).replace('AlphaEarth + covariates (74)', 'AlphaEarth + buildings/lights').replace('AlphaEarth only (64)', 'AlphaEarth only')
    g = gu[ok]; tr = train[ok]
    ax = fig.add_subplot(gs[row, 0])
    for gg in GROUPS:
        m_ = g == gg; ax.scatter(um_u[m_, 0], um_u[m_, 1], s=6 if gg.startswith('DRC') else 4, color=GC[gg], marker='D' if gg.startswith('DRC') else 'o', lw=0, alpha=0.9)
    ax.set_title(f'{name}: units', fontsize=7); js.panel(ax, next(letters), x=-0.05)
    ax = fig.add_subplot(gs[row, 1])
    sc = ax.scatter(um_u[:, 0], um_u[:, 1], c=logd[ok], cmap='viridis', s=np.where(tr, 4, 7), edgecolors=np.where(tr, 'none', 'black'),
                    linewidths=np.where(tr, 0, 0.35), vmin=0.5, vmax=3.5)
    cb = fig.colorbar(sc, ax=ax, shrink=0.8, aspect=20, pad=0.01); cb.set_label('log$_{10}$ people per km$^2$', fontsize=6.5)
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=6, width=0.4, length=2)
    ax.set_title(f'{name}: density', fontsize=7); js.panel(ax, next(letters), x=-0.05)
    ax = fig.add_subplot(gs[row, 2]); gp = gu[u][pix]
    for gg in GROUPS:
        m_ = gp == gg; ax.scatter(um_p[m_, 0], um_p[m_, 1], s=0.3, color=GC[gg], alpha=0.35, lw=0, rasterized=True)
    ax.set_title(f'{name}: 160 m pixels', fontsize=7); js.panel(ax, next(letters), x=-0.05)
for ax in fig.axes:
    if ax.get_label() == '<colorbar>': continue
    ax.set_xticks([]); ax.set_yticks([]); [ax.spines[s].set_visible(True) for s in ax.spines]
    for s in ax.spines.values(): s.set_linewidth(0.4)
fig.legend(handles=[Line2D([], [], marker='D' if gg.startswith('DRC') else 'o', ls='', color=GC[gg], ms=4, label=l) for gg, l in zip(GROUPS, GLAB)]
           + [Line2D([], [], marker='o', ls='', mfc='white', mec='black', mew=0.4, ms=4, label='DRC zone (outlined, b, e)')],
           loc='outside lower center', ncol=6, fontsize=6.5, handletextpad=0.3, columnspacing=1.2)
fig.savefig(os.path.join(OUT, 'fig6_feature_coverage.png')); plt.close(fig)
print('saved figures/fig6_feature_coverage.png')
