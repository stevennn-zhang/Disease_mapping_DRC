"""Resample WorldPop Global2 covariates (data/cov/{ISO}/, 100 m, EPSG:4326) onto each downloaded AlphaEarth 160 m UTM tile.
Bands: gl_count, gl_area, ms_count, ms_area, built_S, built_V (summed over the 160 m pixel), viirs (averaged).
Year matching: AlphaEarth 2018 -> night lights 2018, built-up 2018; AlphaEarth 2025 -> night lights 2023 (latest), built-up 2025.
Buildings (Google/Microsoft footprints, ~2022-23) are a single snapshot. Country files are combined
(each is no-data outside its country). NaN = no covariate file covers the pixel.
usage: cov_stack.py ROOT -> data/cov/tiles/{year}/{utm}/{tile}.tif
"""
import os, sys, glob, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling, transform_bounds

R_ = sys.argv[1]; C_ = os.path.join(R_, 'data', 'cov')
BANDS = [('gl_count', 'buildings_count_BCB_gl', 'sum'), ('gl_area', 'buildings_total_area_BCB_gl', 'sum'),
         ('ms_count', 'buildings_count_BCB_ms', 'sum'), ('ms_area', 'buildings_total_area_BCB_ms', 'sum'),
         ('built_S', 'built_S_GHS_U_wFGW_100m_v1_{by}', 'sum'), ('built_V', 'built_V_GHS_U_wFGW_100m_v1_{by}', 'sum'),
         ('viirs', 'viirs_nvf_{vy}_100m', 'average')]   # distance to roads dropped: DRC file (823 MB) too slow to download
YEARS = {2018: dict(by=2018, vy=2018), 2025: dict(by=2025, vy=2023)}
ISO = ['COD', 'RWA', 'UGA', 'BDI']

def src_files(pattern):
    return [f for iso in ISO for f in glob.glob(os.path.join(C_, iso, f'*{pattern}*.tif'))]

def stack(job):
    year, tile = job
    dst = os.path.join(C_, 'tiles', str(year), os.path.basename(os.path.dirname(tile)), os.path.basename(tile))
    if os.path.exists(dst): return 'skip'
    with rasterio.open(tile) as t: prof = dict(crs=t.crs, transform=t.transform, height=t.height, width=t.width); tb = t.bounds
    tb4326 = transform_bounds(prof['crs'], 'EPSG:4326', *tb)
    out = np.full((len(BANDS), prof['height'], prof['width']), np.nan, np.float32)
    for b, (name, pat, how) in enumerate(BANDS):
        for f in src_files(pat.format(**YEARS[year])):
            with rasterio.open(f) as s:
                sb = s.bounds
                if sb.left > tb4326[2] or sb.right < tb4326[0] or sb.bottom > tb4326[3] or sb.top < tb4326[1]: continue
                tmp = np.full((prof['height'], prof['width']), np.nan, np.float32)
                reproject(rasterio.band(s, 1), tmp, src_nodata=s.nodata, dst_nodata=np.nan, dst_transform=prof['transform'],
                          dst_crs=prof['crs'], resampling=getattr(Resampling, how))
                ok = np.isfinite(tmp) & ~np.isfinite(out[b]); out[b][ok] = tmp[ok]
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with rasterio.open(dst + '.part', 'w', driver='GTiff', count=len(BANDS), dtype='float32', nodata=np.nan, compress='deflate',
                       tiled=True, blockxsize=256, blockysize=256, **prof) as o:
        o.write(out); o.descriptions = tuple(b[0] for b in BANDS)
    os.replace(dst + '.part', dst); return 'ok'

if __name__ == '__main__':
    for name, pat, _ in BANDS:
        for y, kw in YEARS.items():
            fs = src_files(pat.format(**kw)); print(f'{name} {y}: {len(fs)} country files') if len(fs) != 4 else None
    jobs = [(y, f) for y in YEARS for f in sorted(glob.glob(os.path.join(R_, 'data', 'aef', str(y), '*', '*.tif')))]
    if len(sys.argv) > 2: jobs = jobs[:int(sys.argv[2])]
    t = time.time(); print(f'{len(jobs)} tiles', flush=True)
    with ProcessPoolExecutor(6) as ex:
        for i, r in enumerate(ex.map(stack, jobs, chunksize=2)):
            if (i + 1) % 25 == 0 or i + 1 == len(jobs): print(f'  {i + 1}/{len(jobs)} {time.time() - t:.0f}s', flush=True)
    print('done')
