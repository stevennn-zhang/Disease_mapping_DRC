"""Download AlphaEarth Foundations annual satellite embeddings (64-d) at reduced resolution, no account needed.

Source: public mirror of GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL on Source Cooperative (data.source.coop/tge-labs/aef),
CC BY 4.0: "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind."
Not officially supported by Google.

Each source tile is an 8192x8192 int8 COG (10 m, 64 bands) with built-in overviews (each overview pixel = mean of the 10 m
vectors under it, renormalised to unit length). We read one overview level over HTTP (no full-file download), flip it
(the mirror's COGs are stored bottom-up), and write a normal top-down GeoTIFF in the tile's UTM CRS, still int8
(de-quantise later with sign(v) * (v/127.5)^2; -128 = no data).

Jobs: 2018 embeddings for the 2018 outbreak zones; 2025 for the 2026 outbreak zones; 2018, 2022 (census year), 2025 for Rwanda;
2018 and 2025 for all training units in data/aef/labels.gpkg (Rwanda, Uganda, Burundi).
usage: [RES=160] aef_download.py ROOT PATH_TO_aef_index.csv
"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, geopandas as gpd, shapely, rasterio
from rasterio.transform import from_origin

R_, IDX = sys.argv[1], sys.argv[2]; OUT = os.path.join(R_, 'data', 'aef'); RES = int(os.environ.get('RES', 160)); F = RES // 10
Z = gpd.read_file(os.path.join(R_, 'data/zones/zs2019/RDC_Zone_de_sante_04012019.shp')).set_index('ZSCode').to_crs(4326)
area = {'r2018': Z.loc[pd.read_csv(os.path.join(R_, 'data/zone_pop.csv')).ZSCode].union_all(),
        'r2026': Z.loc[pd.read_csv(os.path.join(R_, 'data/zone_pop_2026.csv')).ZSCode].union_all(),
        'rwanda': shapely.box(28.85, -2.85, 30.9, -1.04)}
want = {'r2018': [2018], 'r2026': [2025], 'rwanda': [2018, 2022, 2025]}
LAB = os.path.join(R_, 'data/aef/labels.gpkg')                        # training countries (aef_labels.py): 2018 and 2025
if os.path.exists(LAB): area['labels'] = gpd.read_file(LAB).to_crs(4326).union_all().buffer(0.01); want['labels'] = [2018, 2025]

parts = [c[c.year.isin([2018, 2022, 2025]) & (c.wgs84_east > 17) & (c.wgs84_west < 36) & (c.wgs84_south < 6) & (c.wgs84_north > -6)]
         for c in pd.read_csv(IDX, chunksize=20000)]
g = pd.concat(parts); g = gpd.GeoDataFrame(g, geometry=gpd.GeoSeries.from_wkt(g.WKT), crs=4326).drop(columns='WKT')
keep = np.zeros(len(g), bool)
for k, geom in area.items():
    hit = g.intersects(geom).values & g.year.isin(want[k]).values; g[k] = hit; keep |= hit
g = g[keep].reset_index(drop=True); g.to_file(os.path.join(OUT, 'tiles.gpkg'))
print(f'{len(g)} tiles to fetch at {RES} m: ' + ', '.join(f'{y}: {(g.year == y).sum()}' for y in sorted(g.year.unique())), flush=True)

def fetch(row):
    name = os.path.basename(row.path).replace('.tiff', '.tif'); dst = os.path.join(OUT, str(row.year), row.utm_zone, name)
    if os.path.exists(dst): return 'skip'
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    url = '/vsicurl/https://data.source.coop/' + row.path.split('opendata.source.coop/')[1]
    for attempt in range(4):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MAX_RETRY='3', GDAL_HTTP_RETRY_DELAY='2'):
                with rasterio.open(url) as r:
                    assert r.transform.e > 0, 'expected bottom-up tile'
                    h, w = r.height // F, r.width // F
                    a = r.read(out_shape=(r.count, h, w))[:, ::-1, :]           # flip to top-down
                    west, north = r.transform.c, r.transform.f + r.height * r.transform.e
                    prof = dict(driver='GTiff', height=h, width=w, count=r.count, dtype='int8', crs=r.crs, nodata=-128,
                                transform=from_origin(west, north, RES, RES), compress='deflate', tiled=True, blockxsize=256, blockysize=256)
            with rasterio.open(dst + '.part', 'w', **prof) as o: o.write(a)
            os.replace(dst + '.part', dst); return 'ok'
        except Exception as e:
            err = e; time.sleep(5 * (attempt + 1))
    return f'FAILED {name}: {err}'

t = time.time(); done = 0
with ThreadPoolExecutor(8) as ex:
    for res in ex.map(fetch, g.itertuples()):
        done += 1
        if res.startswith('FAILED'): print(res, flush=True)
        if done % 20 == 0 or done == len(g): print(f'  {done}/{len(g)} tiles, {time.time() - t:.0f}s', flush=True)
print('done')
