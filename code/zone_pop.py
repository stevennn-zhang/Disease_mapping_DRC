"""Population per health zone (North Kivu, Ituri, South Kivu) from each population source, and how much they disagree.
usage: zone_pop.py ROOT   -> data/zone_pop.csv
"""
import os, sys, glob, csv, unicodedata
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.features import rasterize
from rasterio.merge import merge
from rasterio.windows import from_bounds

R = sys.argv[1]; D = os.path.join(R, 'data')
norm = lambda s: unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower().replace('-', '').replace(' ', '').replace("'", '')
Z = gpd.read_file(os.path.join(D, 'zones/zs2019/RDC_Zone_de_sante_04012019.shp'))
REGION = os.environ.get('REGION', '2018')                         # 2018: 3 provinces; 2026: the 8 provinces reached by the 2026 outbreak
PROV = {'2018': ['Nord-Kivu', 'Ituri', 'Sud-Kivu'],
        '2026': ['Nord-Kivu', 'Ituri', 'Sud-Kivu', 'Tshopo', 'Haut-Uele', 'Bas-Uele', 'Nord-Ubangi', 'Sud-Ubangi']}[REGION]
Z = Z[Z.PROVINCE.isin(PROV)].reset_index(drop=True)
Z['zid'] = np.arange(1, len(Z) + 1)
out = Z[['Nom', 'PROVINCE', 'ZSCode']].copy()
out['area_km2'] = Z.to_crs(6933).area.values / 1e6

# official health-system population (OCHA / Ministry of Health)
off = pd.read_excel(os.path.join(D, 'zones/pop_zs_2019_2020.xlsx'), sheet_name='Zone de sante_Pop')
out['official_2019'] = Z.ZSCode.map(dict(zip(off['Pcode ZS'], off['Pop_2019']))).values

def zonal(src_path_or_ds, label, up=1):
    ds = rasterio.open(src_path_or_ds) if isinstance(src_path_or_ds, str) else src_path_or_ds
    zz = Z.to_crs(ds.crs)
    win = from_bounds(*zz.total_bounds, ds.transform).round_offsets().round_lengths()
    a = ds.read(1, window=win, masked=True, boundless=True, fill_value=0).filled(0).astype('float64'); a[~np.isfinite(a) | (a < 0)] = 0   # boundless: a raster smaller than the region must not shift
    tf = ds.window_transform(win)
    if up > 1:                                                        # split each coarse cell into up x up sub-cells (equal shares)
        a = np.kron(a, np.ones((up, up))) / up ** 2; tf = tf * rasterio.Affine.scale(1 / up)
    lab = rasterize(zip(zz.geometry, zz.zid), out_shape=a.shape, transform=tf, fill=0, dtype='int32')
    s = np.bincount(lab.ravel(), weights=a.ravel(), minlength=len(Z) + 1)[1:]
    out[label] = s; print(f'  {label}: region total {s.sum() / 1e6:.2f} M', flush=True)

P = os.path.join(D, 'pop')
for f, lab in [('worldpop_2019_1km_unadj.tif', 'worldpop_1km_2019'), ('worldpop_2020_constrained.tif', 'worldpop_constrained_2020')]:
    if os.path.exists(os.path.join(P, f)): zonal(os.path.join(P, f), lab, up=10 if '1km' in f else 1)
tiles = sorted(glob.glob(os.path.join(P, 'ghs', '*.tif')))
if tiles:
    mosaic, tf = merge([rasterio.open(t) for t in tiles]); prof = rasterio.open(tiles[0]).profile
    prof.update(height=mosaic.shape[1], width=mosaic.shape[2], transform=tf)
    with rasterio.MemoryFile() as mf:
        with mf.open(**prof) as ds: ds.write(mosaic)
        zonal(mf.open(), 'ghs_pop_2020', up=10)
meta = glob.glob(os.path.join(P, 'meta', '*.tif'))
if meta and not os.environ.get('NO_META'): zonal(meta[0], 'meta_hrsl_2020')
bu = os.path.join(P, 'worldpop_bottomup_v4_4', 'COD_population_v4_4_gridded', 'COD_Population_v4_4_gridded.tif')
if os.path.exists(bu): zonal(bu, 'worldpop_bottomup_2023')   # WorldPop/GRID3 bottom-up v4.4 (malaria-campaign household registration; mostly 2023)

# outbreak data: total cases and first week per zone
if REGION == '2026':                                                 # 2026 Bundibugyo outbreak: final cumulative confirmed cases, first day with cases
    b = pd.read_csv(os.path.join(D, 'extra/bvd2026_cases.csv'), low_memory=False)
    b = b[(b.location_level == 3) & (b.measure == 'cases') & (b.case_classification == 'confirmed')].copy()
    b['ZSCode'] = b.location_code.str[:6] + 'ZS' + b.location_code.str[6:]
    miss = sorted(set(b.ZSCode) - set(Z.ZSCode)); print('2026 codes not in study-region polygons:', miss)
    b = b.sort_values('reference_date'); fin = b.groupby('ZSCode').value.last()
    fd = b[b.value > 0].groupby('ZSCode').reference_date.min()
    out['cases'] = Z.ZSCode.map(fin).fillna(0).values; out['first_day'] = Z.ZSCode.map(fd).values
    out.to_csv(os.path.join(D, 'zone_pop_2026.csv'), index=False)
rows = list(csv.reader(open(os.path.join(D, 'cases/ebola_drc.csv'))))
alias = {'nyankunde': 'nyakunde'}
cases, first = {}, {}
for r in rows[2:]:
    if not r or not r[1].strip() or 'total' in r[1].lower(): continue
    k = norm(r[1].strip()); k = alias.get(k, k); v = [int(x) if x.strip() else 0 for x in r[3:]]
    cases[k] = cases.get(k, 0) + sum(v)
    nz = [i for i, x in enumerate(v) if x > 0]
    if nz: first[k] = min(first.get(k, 999), nz[0])
keys = [norm(n) for n in Z.Nom]
if REGION == '2026': cases = {}
else: out['cases'] = [cases.get(k, 0) for k in keys]; out['first_week'] = [first.get(k, np.nan) for k in keys]
assert set(cases) <= set(keys), set(cases) - set(keys)
if REGION == '2018': out.to_csv(os.path.join(D, 'zone_pop.csv'), index=False)

# disagreement between sources
srcs = [c for c in out.columns if c.startswith(('official', 'worldpop', 'ghs', 'meta', 'ours'))]
print(f'\n{len(out)} zones; sources: {srcs}')
print('\nregion totals (millions):', {s: round(out[s].sum() / 1e6, 2) for s in srcs})
L = np.log(out[srcs].clip(lower=1))
rel = L.sub(L.mean(1), axis=0)                                      # log deviation from the zone's cross-source mean
spread = np.exp(L.max(1) - L.min(1))                                 # max/min ratio across sources per zone
out['max_over_min'] = spread
print('\nmax/min ratio across sources per zone: median %.2f, IQR %.2f-%.2f, share of zones > 1.5x: %.2f, > 2x: %.2f'
      % (spread.median(), spread.quantile(.25), spread.quantile(.75), (spread > 1.5).mean(), (spread > 2).mean()))
inf = out.cases > 0
print('  infected zones only: median %.2f, share > 1.5x: %.2f, > 2x: %.2f' % (spread[inf].median(), (spread[inf] > 1.5).mean(), (spread[inf] > 2).mean()))
print('\nSpearman rank correlation of zone population between sources:'); print(out[srcs].corr('spearman').round(3).to_string())
print('\nSD of log population ratio between pairs (0.1 ~ 10% typical disagreement):')
for i, a in enumerate(srcs):
    print('  ' + a.ljust(26) + ' '.join(f'{np.std(L[a] - L[b]):5.2f}' for b in srcs))
big = out.area_km2 > 500
print('\nzones > 500 km2 only (n=%d): median max/min %.2f, share > 1.5x %.2f, > 2x %.2f' % (big.sum(), spread[big].median(), (spread[big] > 1.5).mean(), (spread[big] > 2).mean()))
# merge each city with its neighbouring zones so polygon precision cannot matter
clusters = {'Butembo area': ['Butembo', 'Katwa', 'Kalunguta', 'Musienene', 'Vuhovi', 'Masereka'], 'Beni area': ['Beni', 'Mabalako', 'Oicha', 'Mutwanga', 'Kyondo'],
            'Goma area': ['Goma', 'Karisimbi', 'Nyiragongo'], 'Bunia area': ['Bunia', 'Rwampara', 'Nyakunde', 'Komanda'], 'Bukavu area': ['Ibanda', 'Kadutu', 'Bagira']}
print('\ncity clusters (population in thousands):')
for c, members in clusters.items():
    m = out.Nom.isin(members); v = out.loc[m, srcs].sum()
    print(f'  {c:<13} ({m.sum()} zones) ' + '  '.join(f'{k}={v[k] / 1e3:.0f}' for k in srcs) + f'   max/min {v.max() / v.min():.2f}')
show = out[inf].sort_values('cases', ascending=False)
pd.set_option('display.width', 250)
print('\ninfected zones (population in thousands):')
print(show[['Nom', 'PROVINCE', 'cases', 'first_week'] + srcs + ['max_over_min']].assign(**{s: (show[s] / 1e3).round(0) for s in srcs}).to_string(index=False))
