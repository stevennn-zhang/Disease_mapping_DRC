"""Figures 6-7 from e3_where_and_predict.py: where population maps change the model fit, and how they change forecasts.
usage: figS_where_and_forecasts.py ROOT  (after e3 for REGION=2018 and 2026) -> figures/supplementary/figS1_where_maps_matter.png, figS2_forecasts_by_map.png
       figures/fig7_forecasts_by_map.png
"""
import os, sys
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

R = sys.argv[1]; D = os.path.join(R, 'data'); F = os.path.join(R, 'figures', 'supplementary'); os.makedirs(F, exist_ok=True)
INK, INK2, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#fcfcfb'
BLUE = ['#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b']
ORANGE = ['#fde3d3', '#f8b998', '#f19164', '#eb6834', '#b84a1d']
NEUTRAL, SEEDC = '#f0efec', '#52514e'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica Neue', 'Arial', 'DejaVu Sans'], 'font.size': 9,
                     'text.color': INK, 'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'figure.dpi': 200})
NAME = {'official_2019': 'Official (Ministry of Health)', 'worldpop_1km_2019': 'WorldPop 1 km', 'worldpop_constrained_2020': 'WorldPop constrained',
        'meta_hrsl_2020': 'Meta high-resolution', 'ghs_pop_2020': 'GHS-POP', 'worldpop_bottomup_2023': 'WorldPop bottom-up (2023)',
        'ours_embeddings': 'Ours: AlphaEarth', 'ours_covariates': 'Ours: buildings + lights', 'ours_combined': 'Ours: combined'}
ZS = gpd.read_file(os.path.join(D, 'zones/zs2019/RDC_Zone_de_sante_04012019.shp')).set_index('ZSCode').to_crs(32735)
REG = {}
for r in ('2018', '2026'):
    e = pd.read_csv(os.path.join(D, f'e3_{r}.csv')); g = ZS.loc[e.ZSCode].reset_index()[['ZSCode', 'PROVINCE', 'geometry']]
    g = gpd.GeoDataFrame(pd.concat([g, e.drop(columns=['ZSCode'])], axis=1), crs=ZS.crs)
    maps = [c[3:] for c in e.columns if c.startswith('ll_') and c not in ('ll_equal', 'll_ours_combined')]   # combined model: dominated in CV, not shown
    lon = g.geometry.representative_point().to_crs(4326).x.values
    east = lon > 27.0 if r == '2026' else np.ones(len(g), bool)          # 2026: zoom on the eastern epidemic
    focus = g[(g.cases > 0) & east]
    west_hit = (g.cases > 0) & ~east
    REG[r] = dict(g=g, maps=maps, best=max(maps, key=lambda q: e[f'll_{q}'].sum()), bounds=focus.buffer(50e3).total_bounds,
                  prov=g.dissolve('PROVINCE'), west=int(west_hit.sum()),
                  west_p=float(g.loc[west_hit, [f'p_{q}' for q in maps]].max().max()) if west_hit.any() else 0.0)
TITLE = {'2018': '2018–20 outbreak (North Kivu / Ituri)', '2026': '2026 outbreak (8 provinces)'}

def frame(ax, info):
    b = info['bounds']; ax.set_xlim(b[0], b[2]); ax.set_ylim(b[1], b[3]); ax.set_axis_off()
    info['prov'].boundary.plot(ax=ax, color=INK2, lw=0.5)

def paint(ax, g, values, bins, colors, edge='white'):
    idx = np.clip(np.digitize(values, bins) - 1, 0, len(colors) - 1)
    g.plot(ax=ax, color=[colors[i] for i in idx], edgecolor=edge, lw=0.25)


def panels(fig, ncol, title_fn):
    sf = fig.subfigures(2, 1, hspace=0.02)
    out = []
    for row, (r, info) in enumerate(REG.items()):
        sf[row].suptitle(title_fn(r, info), x=0.005, ha='left', fontsize=9.5, fontweight='bold', color=INK)
        out.append((r, info, sf[row].subplots(1, ncol)))
    return out

def label(ax, g, idx):
    for i in idx:
        p = g.geometry[i].representative_point()
        ax.annotate(g.Nom[i], (p.x, p.y), xytext=(4, 2), textcoords='offset points', fontsize=6.5, color=INK,
                    bbox=dict(boxstyle='round,pad=0.1', fc=SURF, ec='none', alpha=0.85))

# ---------- Figure 6: zone contributions to the fit difference ----------
ncol = max(len(v['maps']) for v in REG.values())
fig = plt.figure(figsize=(2.35 * ncol, 7.6), layout='constrained')
DB = [-1e9, -3, -1, -0.25, 0.25, 1, 3, 1e9]; DC = [ORANGE[4], ORANGE[2], ORANGE[0], NEUTRAL, BLUE[0], BLUE[2], BLUE[4]]
rows = panels(fig, ncol, lambda r, i: f'{TITLE[r]}: each panel compared with the best map, {NAME[i["best"]]}'
              + (f'  (zoomed to the east; {i["west"]} zones farther west also had cases)' if i['west'] else ''))
for r, info, axs in rows:
    g, best = info['g'], info['best']
    for col, q in enumerate([x for x in info['maps'] if x != best] + ['equal']):
        ax = axs[col]; d = g[f'll_{q}'] - g[f'll_{best}']
        paint(ax, g, d.values, DB, DC); frame(ax, info)
        ax.set_title(f'{NAME.get(q, "Equal population (no map)")}\ntotal {d.sum():+.1f}', loc='left', fontsize=8, color=INK)
        label(ax, g, d.abs().nlargest(2).index)
    for col in range(len(info['maps']), ncol): axs[col].set_axis_off()
labs = ['≤ −3', '−3 to −1', '−1 to −0.25', '≈ 0', '0.25 to 1', '1 to 3', '≥ 3']
fig.legend(handles=[Patch(fc=c, ec='none', label=l) for c, l in zip(DC, labs)], loc='outside lower center', ncol=7, frameon=False, fontsize=8,
           title='log-likelihood in the zone, this map minus the best map   (orange = this map fits worse there, blue = better)', title_fontsize=8)
fig.suptitle('Where the choice of population map changes the model fit\n'
             'SEIR metapopulation model fitted separately with each map; whole-outbreak totals of about 2 or more are meaningful',
             x=0.005, ha='left', fontsize=11, fontweight='bold')
fig.savefig(os.path.join(F, 'figS1_where_maps_matter.png')); plt.close(fig)

# ---------- Figure 7: forecasts from the first 14 days ----------
ncol = max(len(v['maps']) for v in REG.values()) + 1
fig = plt.figure(figsize=(2.35 * ncol, 7.8), layout='constrained')
PB = [0, 0.05, 0.25, 0.5, 0.75, 1.01]; PC = [NEUTRAL] + BLUE[0:4]
RB = [0, 0.05, 0.1, 0.2, 0.3, 1.01]; RC = [NEUTRAL] + ORANGE[0:4]
rows = panels(fig, ncol, lambda r, i: f'{TITLE[r]}: {int(i["g"].seeded.sum())} zones with cases in the first 14 days, '
              f'{int(((~i["g"].seeded) & i["g"].obs_hit_by_H).sum())} more within the next 120 days'
              + (f'  (zoomed to the east; {i["west"]} zones farther west also had cases, all given ≤ {i["west_p"]:.0%} by every map)' if i['west'] else ''))
for r, info, axs in rows:
    g = info['g']; obs = g[(~g.seeded) & g.obs_hit_by_H]; seeded = g[g.seeded]
    for col, q in enumerate(info['maps'] + ['range']):
        ax = axs[col]
        if q == 'range':
            v = g[[f'p_{m}' for m in info['maps']]]; rng_ = v.max(1) - v.min(1); paint(ax, g, rng_.values, RB, RC)
            ax.set_title('Difference between maps\n(highest − lowest probability)', loc='left', fontsize=8)
            label(ax, g, rng_[~g.seeded].nlargest(2).index)
        else:
            paint(ax, g, g[f'p_{q}'].values, PB, PC); ax.set_title(f'{NAME[q]}\nexpected zones with cases: {g[f"p_{q}"].sum():.0f}', loc='left', fontsize=8)
        seeded.plot(ax=ax, color=SEEDC, edgecolor='white', lw=0.25)
        c = obs.geometry.representative_point(); ax.scatter(c.x, c.y, s=5, color=INK, zorder=5, lw=0)
        frame(ax, info)
    for col in range(len(info['maps']) + 1, ncol): axs[col].set_axis_off()
h = ([Patch(fc=c, ec='none', label=l) for c, l in zip(PC, ['< 5%', '5–25%', '25–50%', '50–75%', '≥ 75%'])]
     + [Patch(fc=c, ec='none', label=l) for c, l in zip(RC[1:], ['diff. 0.05–0.1', '0.1–0.2', '0.2–0.3', '≥ 0.3'])]
     + [Patch(fc=SEEDC, ec='none', label='cases in first 14 days'), Line2D([], [], marker='o', ls='', color=INK, ms=3, label='observed cases, next 120 days')])
fig.legend(handles=h, loc='outside lower center', ncol=6, frameon=False, fontsize=7.5,
           title='blue: probability of ≥ 1 reported case within 120 days     orange: difference between maps', title_fontsize=8)
fig.suptitle('How the population map changes an early forecast of where Ebola spreads\n'
             'Each map’s fitted SEIR model, 300 simulations from the first 14 days, spread only by travel between zones; differences below ~0.1 are simulation noise',
             x=0.005, ha='left', fontsize=11, fontweight='bold')
fig.savefig(os.path.join(F, 'figS2_forecasts_by_map.png')); plt.close(fig)
print('saved figures/supplementary/figS1_where_maps_matter.png, figS2_forecasts_by_map.png')
