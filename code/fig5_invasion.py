"""Invasion figure in the alternative journal style (see journal_style.py). Same data and fits as fig13_invasion.py.
Rows: 2026, 2018-20 (2026 phone data as proxy). a, d: share of the epicenter cohorts' travelers going to each target zone under
fitted gravity (official map) vs the phone data (log scales; zero/no-data shares at the floor). b, e: per population map, invasion
log-likelihood under gravity (open), phone (cross) and mixture (filled), relative to the best map under gravity; blue band =
range across maps. c, f: likelihood-ratio statistic (mixture vs gravity): permutation null (light blue), refitted zone bootstrap
(blue outline), observed (red line); invaded zones in vermilion, no-data zones as orange triangles.
usage: fig5_invasion.py ROOT (after e8, e8b) -> figures/fig5_invasion.png
"""
import os, sys, json, importlib.util
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import journal_style as js
R = sys.argv[1]; D = os.path.join(R, 'data'); OUT = js.outdir(R); ST = js.MAPSTYLE; OI = js.OI
spec = importlib.util.spec_from_file_location('e8', os.path.join(here, 'e8_mobility_invasion.py'))
e8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e8)
J = json.load(open(os.path.join(D, 'e8_mobility.json'))); NPZ = np.load(os.path.join(D, 'e8b_mobility_robust.npz'))
TITLE = {'2026': '2026', '2018': '2018–20 (2026 phone data)'}

fig = plt.figure(figsize=(js.WIDTH, 5.0), layout='constrained')
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1.15, 0.95])
letters = iter('abcdef')
for row, r in enumerate(('2026', '2018')):
    S = e8.setup(r); N = S['X']['zp']['official_2019'].values.astype(float); fg = e8.fit(S, N, 'gravity')
    a, Dk, g = fg.x[5], np.exp(fg.x[6]), np.exp(fg.x[7]); groups = S['M'].groups
    sg = sum(e8.grav_share(S, N, oi, a, Dk, g) for oi, _, _ in groups) / len(groups)
    sp = sum(sh * (~S['coh']) / (sh * (~S['coh'])).sum() for _, sh, _ in groups) / len(groups)
    t = S['tgt']; inv = (S['first'] < S['nW']) & t; floor = 3e-5
    fm = pd.read_csv(os.path.join(D, 'extra', 'fm_ituri_subscriber_days.csv'))
    nd_k = {(e8.sm.norm(pv), e8.sm.norm(z)) for pv, z, f in zip(fm.Province, fm['Health Zone'], fm.Flag) if f == 'No data'}
    zp = S['X']['zp']; nd = np.array([(e8.sm.norm(pv), e8.sm.FM_ALIAS.get(e8.sm.norm(z), e8.sm.norm(z))) in nd_k for pv, z in zip(zp.PROVINCE, zp.Nom)])
    x, y = np.clip(sg, floor, None), np.clip(sp, floor, None)
    ax = fig.add_subplot(gs[row, 0])
    ax.plot([floor, 1], [floor, 1], color=OI['gray'], lw=0.6, ls=(0, (3, 2)))
    ax.scatter(x[t & ~inv & ~nd], y[t & ~inv & ~nd], s=7, facecolors='white', edgecolors=OI['gray'], linewidths=0.5, zorder=2)
    ax.scatter(x[inv & ~nd], y[inv & ~nd], s=10, color=OI['vermilion'], lw=0, zorder=3)
    ax.scatter(x[t & ~inv & nd], np.full((t & ~inv & nd).sum(), floor), s=9, marker='^', facecolors='white', edgecolors=OI['orange'], linewidths=0.6, zorder=2)
    ax.scatter(x[inv & nd], np.full((inv & nd).sum(), floor), s=11, marker='^', color=OI['orange'], lw=0, zorder=3)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(floor * 0.7, 0.5); ax.set_ylim(floor * 0.7, 0.5)
    nm = zp.Nom.values; dis = np.log(y / x)
    for i in [i for i in np.argsort(-dis) if inv[i] and not nd[i]][:2]:
        ax.annotate(nm[i], (x[i], y[i]), xytext=(3, 1), textcoords='offset points', fontsize=5.5)
    ax.set_xlabel('Share of travelers, gravity model'); ax.set_ylabel('Share of travelers, phone data')
    ax.set_title(TITLE[r], fontsize=7); js.panel(ax, next(letters), x=-0.28)
    # b/e
    ax = fig.add_subplot(gs[row, 1])
    maps = [m for m in ST if f'{r}_{m}' in J]; lg = {m: J[f'{r}_{m}']['ll_grav'] for m in maps}; best = max(lg.values())
    lo = min(lg.values()) - best; ax.axvspan(lo, 0, color='#DCEBF7', lw=0, zorder=0)
    for j, m in enumerate(maps[::-1]):
        d = J[f'{r}_{m}']; c, mk = ST[m][1], ST[m][2]; x0 = lg[m] - best
        ax.plot([x0, x0 + d['ll_mix'] - d['ll_grav']], [j, j], color=c if m != 'ours_covariates' else '#B8A200', lw=0.7, zorder=1)
        ax.scatter(x0, j, s=14, facecolors='white', edgecolors=c if m != 'ours_covariates' else 'black', linewidths=0.8, marker=mk, zorder=3)
        ax.scatter(x0 + d['ll_phone'] - d['ll_grav'], j, s=14, color=c if m != 'ours_covariates' else '#B8A200', marker='x', linewidths=0.7, zorder=3)
        ax.scatter(x0 + d['ll_mix'] - d['ll_grav'], j, s=16, color=c, marker=mk, edgecolors='black' if m == 'ours_covariates' else 'none', linewidths=0.3, zorder=4)
    ax.set_yticks(range(len(maps))); ax.set_yticklabels([ST[m][0] for m in maps[::-1]]); ax.tick_params(axis='y', length=0)
    ax.set_ylim(-0.6, len(maps) - 0.4); ax.set_xlabel('Invasion log-likelihood vs best map (gravity)')
    ax.set_title(TITLE[r], fontsize=7); js.panel(ax, next(letters), x=-0.62)
    # c/f
    ax = fig.add_subplot(gs[row, 2])
    LR0, bl, pl = float(NPZ[f'{r}_LR0']), NPZ[f'{r}_boot_LR'], NPZ[f'{r}_perm_LR']
    bins = np.linspace(min(pl.min(), bl.min(), 0) - 0.5, max(bl.max(), LR0) + 2, 40)
    ax.hist(np.clip(pl, bins[0], None), bins=bins, color=OI['sky'], alpha=0.75, lw=0, zorder=2)
    ax.hist(bl, bins=bins, histtype='step', color=OI['blue'], lw=0.9, zorder=3)
    ax.axvline(LR0, color=OI['vermilion'], lw=1.0, zorder=4)
    ax.set_xlabel('Likelihood-ratio statistic'); ax.set_ylabel('Count')
    ax.set_title(TITLE[r], fontsize=7); js.panel(ax, next(letters), x=-0.25)

h = [Line2D([], [], marker='o', ls='', color=OI['vermilion'], ms=3, label='Invaded'),
     Line2D([], [], marker='o', ls='', mfc='white', mec=OI['gray'], ms=3, label='Not invaded'),
     Line2D([], [], marker='^', ls='', color=OI['orange'], ms=3.5, label='No phone data'),
     Line2D([], [], marker='s', ls='', mfc='white', mec='#555555', ms=3.5, label='Gravity (open)'),
     Line2D([], [], marker='x', ls='', color='#555555', ms=3.5, label='Phone only'),
     Line2D([], [], marker='s', ls='', color='#555555', ms=3.5, label='Mixture (filled)'),
     Patch(color=OI['sky'], alpha=0.75, label='Permutation null'), Patch(fill=False, ec=OI['blue'], lw=0.9, label='Zone bootstrap'),
     Line2D([], [], color=OI['vermilion'], lw=1, label='Observed')]
fig.legend(handles=h, loc='outside lower center', ncol=5, fontsize=6.5, handletextpad=0.3, columnspacing=1.0)
fig.savefig(os.path.join(OUT, 'fig5_invasion.png')); plt.close(fig)
print('saved figures/fig5_invasion.png')
