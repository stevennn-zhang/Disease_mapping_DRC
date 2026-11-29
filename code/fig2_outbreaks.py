"""Figure 1 in the alternative journal style (see journal_style.py): the two outbreaks and how much the population maps disagree.
Rows: 2018-20 (104 zones), 2026 (178 zones). Columns: reported cases per zone (log color scale), highest / lowest of the six
existing population maps per zone, weekly reported cases (orange band: first 14 days, used to seed forecasts).
usage: fig2_outbreaks.py ROOT -> figures/fig2_outbreaks.png
"""
import os, sys, importlib.util
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patheffects as pe
from matplotlib.colors import LogNorm

here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import journal_style as js
R = sys.argv[1]; D = os.path.join(R, 'data'); OUT = js.outdir(R)
spec = importlib.util.spec_from_file_location('dl', os.path.join(here, 'data_loader.py'))
dl = importlib.util.module_from_spec(spec); spec.loader.exec_module(dl)
EXIST = ['official_2019', 'worldpop_1km_2019', 'worldpop_constrained_2020', 'ghs_pop_2020', 'meta_hrsl_2020', 'worldpop_bottomup_2023']
CITIES = {'2018': {'Beni': (29.467, 0.491), 'Butembo': (29.289, 0.142), 'Goma': (29.228, -1.679), 'Bunia': (30.252, 1.566), 'Bukavu': (28.857, -2.508)},
          '2026': {'Bunia': (30.252, 1.566), 'Butembo': (29.289, 0.142), 'Goma': (29.228, -1.679),
                   'Kisangani': (25.19, 0.52), 'Buta': (24.73, 2.79), 'Isiro': (27.62, 2.77)}}
SHP = gpd.read_file(os.path.join(D, 'zones/zs2019/RDC_Zone_de_sante_04012019.shp')).set_index('ZSCode')
halo = [pe.withStroke(linewidth=1.6, foreground='white')]

fig = plt.figure(figsize=(js.WIDTH, 5.4), layout='constrained')
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.15])
letters = iter('abcdef')
for row, r in enumerate(('2018', '2026')):
    X = dl.load(R, region=r, dist='road'); zp = X['zp']; daily = X['daily']; days = pd.to_datetime(X['days'])
    Z = SHP.loc[zp.ZSCode].reset_index().to_crs(32735); Z['cases'] = daily.sum(1)
    L = np.log(zp[EXIST].clip(lower=1).values); Z['ratio'] = np.exp(L.max(1) - L.min(1))
    prov = Z.dissolve('PROVINCE'); cxy = gpd.GeoSeries(gpd.points_from_xy(*zip(*CITIES[r].values())), crs=4326).to_crs(32735)
    lab = '2018–20' if r == '2018' else '2026'
    for col, cmap, norm, cbl in (('cases', 'YlOrRd', LogNorm(1, 3000), 'Reported cases'),
                                 ('ratio', 'viridis', LogNorm(1, 10), 'Highest / lowest population estimate')):
        ax = fig.add_subplot(gs[row, 0 if col == 'cases' else 1])
        if col == 'cases':
            Z[Z.cases == 0].plot(ax=ax, color='#e8e8e8', edgecolor='white', lw=0.25)
            Z[Z.cases > 0].plot(ax=ax, column='cases', cmap=cmap, norm=norm, edgecolor='white', lw=0.25)
        else:
            Z.plot(ax=ax, column='ratio', cmap=cmap, norm=norm, edgecolor='white', lw=0.25)
        prov.boundary.plot(ax=ax, color='black', lw=0.4)
        cxy.plot(ax=ax, color='black', markersize=3, zorder=5)
        for nm, p in zip(CITIES[r], cxy):
            ax.annotate(nm, (p.x, p.y), xytext=(2.5, 1.5), textcoords='offset points', fontsize=5.5, zorder=6, path_effects=halo)
        ax.set_axis_off(); ax.set_title(lab, fontsize=7)
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=ax, orientation='horizontal', fraction=0.045, pad=0.02, aspect=28)
        cb.set_label(cbl, fontsize=6.5); cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=6, width=0.4, length=2)
        if col == 'ratio': cb.set_ticks([1, 2, 3, 5, 10]); cb.set_ticklabels(['1', '2', '3', '5', '10'])
        js.panel(ax, next(letters), x=0.0, y=1.0)
    ax = fig.add_subplot(gs[row, 2])
    wk = pd.Series(daily.sum(0), index=days).resample('W-MON', label='left', closed='left').sum()
    if wk.index[-1] + pd.Timedelta(days=6) > days[-1]: wk = wk.iloc[:-1]
    ax.axvspan(days[0], days[0] + pd.Timedelta(days=14), color='#FBE3C4', lw=0, zorder=0)
    ax.bar(wk.index, wk.values, width=6, color=js.OI['blue'], align='edge', zorder=2, lw=0)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)) if r == '2018' else mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y') if r == '2018' else mdates.DateFormatter('%b'))
    ax.set_ylabel('Reported cases per week'); ax.set_title(lab, fontsize=7)
    js.panel(ax, next(letters), x=-0.16)
fig.savefig(os.path.join(OUT, 'fig2_outbreaks.png')); plt.close(fig)
print('saved figures/fig2_outbreaks.png')
