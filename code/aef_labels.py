"""Training labels for the AlphaEarth population model: census-based populations of small areas in Rwanda, Uganda, Burundi.

- Rwanda: 416 sectors (admin 3), 2023 projection from the 2022 census (HDX cod-ps-rwa); NISR boundaries (HDX cod-ab-rwa).
  CV group = district.
- Uganda: 135 districts (admin 2), 2023 projection (UBOS; HDX cod-ps-uga, cod-ab-uga). CV group = 15 spatial clusters.
- Burundi: communes (admin 2), 2022 projection (UNFPA/ISTEEBU; HDX cod-ps-bdi). HDX boundaries now follow the July 2026 reform
  (42 communes), so the old 119 communes come from geoBoundaries (gbOpen BDI ADM2, public domain). Names joined after fixing
  10-character truncation and three spellings; Bujumbura Mairie merged into one unit on both sides. CV group = 10 spatial clusters.
usage: aef_labels.py ROOT -> data/aef/labels.gpkg (country, unit, group, pop, geometry)
"""
import os, sys, unicodedata
import numpy as np, pandas as pd, geopandas as gpd
from sklearn.cluster import KMeans

D_ = os.path.join(sys.argv[1], 'data')
nm = lambda s: unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower().replace(' ', '').replace('-', '').replace("'", '')

def clusters(g, k):
    c = g.to_crs(6933).geometry.centroid
    return KMeans(k, n_init=10, random_state=0).fit_predict(np.c_[c.x, c.y])

# Rwanda
s = gpd.read_file(os.path.join(D_, 'rwanda/shp/rwa_adm3_2006_NISR_WGS1984_20181002.shp')).to_crs(4326)
p = pd.read_csv(os.path.join(D_, 'rwanda/rwa_admpop_adm3_2023.csv')).set_index('ADM3_PCODE').T_TL
rw = gpd.GeoDataFrame(dict(country='RWA', unit=s.ADM3_PCODE, group='RWA-' + s.ADM2_PCODE, pop=s.ADM3_PCODE.map(p).values), geometry=s.geometry.values, crs=4326)

# Uganda
s = gpd.read_file(os.path.join(D_, 'uga/shp/uga_admin2.shp')).to_crs(4326)
p = pd.read_csv(os.path.join(D_, 'uga/pop_adm2.csv'), encoding='latin1').set_index('ADM2_PCODE').T_TL
ug = gpd.GeoDataFrame(dict(country='UGA', unit=s.adm2_pcode, pop=s.adm2_pcode.map(p).values), geometry=s.geometry.values, crs=4326)
ug['group'] = ['UGA-%d' % k for k in clusters(ug, 15)]

# Burundi
g = gpd.read_file(os.path.join(D_, 'bdi/gb_adm2.geojson')).to_crs(4326)
p = pd.read_csv(os.path.join(D_, 'bdi/pop_adm2.csv'), encoding='latin1'); p.columns = [c.lstrip('﻿').lstrip('ï»¿') for c in p.columns]
p['T_TL'] = pd.to_numeric(p.T_TL, errors='coerce')
mairie = p.ADM1_NAME.str.contains('Mairie', case=False)
pp = p[~mairie].assign(k=lambda d: d.ADM2_NAME.map(nm))
pp.loc[pp.k == 'butaganzwa', 'k'] = 'butaganzwa_' + pp.loc[pp.k == 'butaganzwa', 'ADM1_NAME'].map(nm)   # two communes share the name
pp = pd.concat([pp[['k', 'T_TL']], pd.DataFrame(dict(k=['bujumbaramairie'], T_TL=[p[mairie].T_TL.sum()]))])
alias = {'mugongoman': 'mugougomanga', 'nyabitsind': 'nyabitsunda', 'nyanrusang': 'nyarusange', 'kanyosha1': 'kanyosha'}
g['k'] = g.shapeName.map(nm)
g.loc[g.k.isin(['muha', 'mukaza', 'ntahangwa']), 'k'] = 'bujumbaramairie'
bt = g.k == 'butaganzwa'; g.loc[bt, 'k'] = np.where(g[bt].geometry.representative_point().x < 30.0, 'butaganzwa_kayanza', 'butaganzwa_ruyigi')
g = g.dissolve('k').reset_index()
def match(k):
    k = alias.get(k, k)
    if k in set(pp.k): return k
    c = [x for x in pp.k if x.startswith(k) or alias.get(x, x).startswith(k) or x.startswith(alias.get(k, k))]
    c = c or [x for x in pp.k if alias.get(k, k)[:8] == x[:8]]
    return c[0] if len(c) == 1 else None
g['pk'] = g.k.map(match)
miss = g[g.pk.isna()].k.tolist(); unused = sorted(set(pp.k) - set(g.pk))
print(f'Burundi: {len(g)} shapes, unmatched shapes {miss}, unused population rows {unused}')
assert not miss and not unused and not g.pk.duplicated().any()
bd = gpd.GeoDataFrame(dict(country='BDI', unit='BDI-' + g.pk, pop=g.pk.map(pp.set_index('k').T_TL).values), geometry=g.geometry.values, crs=4326)
bd['group'] = ['BDI-%d' % k for k in clusters(bd, 10)]

L = pd.concat([rw, ug, bd], ignore_index=True); assert L['pop'].notna().all() and (L['pop'] > 0).all()
L['area_km2'] = L.to_crs(6933).area.values / 1e6
L.to_file(os.path.join(D_, 'aef/labels.gpkg'))
for c, d in L.groupby('country'):
    print(f'{c}: {len(d)} units, {d.group.nunique()} CV groups, population {d["pop"].sum() / 1e6:.1f} M, median unit {d["pop"].median():.0f} people / {d.area_km2.median():.0f} km2')
