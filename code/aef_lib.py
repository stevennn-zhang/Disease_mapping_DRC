"""Shared helpers for the AlphaEarth population map: per-pixel embeddings labelled by the polygon (sector / health zone) they fall in.

iter_tiles(root, year, gdf) yields (X, uid) per downloaded 160 m tile: X = de-quantised embeddings (npix x 64, float32),
uid = 0-based row of gdf containing each pixel centre. Pixels are kept only inside the longitude strip of the tile's UTM zone,
so pixels in the overlap of adjacent UTM zones are counted once.
"""
import os, glob
import numpy as np, geopandas as gpd, shapely, rasterio
from rasterio.features import rasterize

PIX_KM2 = 0.16 ** 2


def dequant(a):
    a = a.astype(np.float32)
    return np.sign(a) * (a / 127.5) ** 2


COV_NAMES = ['log_gl_count', 'log_gl_area', 'log_ms_count', 'log_ms_area', 'log_mean_bldg_area', 'has_bldg',
             'log_built_S', 'log_built_V', 'log_viirs', 'cov_missing']


def cov_features(c):
    """raw covariate bands (gl_count, gl_area, ms_count, ms_area, built_S, built_V, viirs) -> model features"""
    miss = ~np.isfinite(c).all(1); c = np.nan_to_num(np.clip(c, 0, None))
    gl_c, gl_a, ms_c, ms_a, bS, bV, nl = c.T
    f = [np.log1p(gl_c), np.log1p(gl_a), np.log1p(ms_c), np.log1p(ms_a), np.log1p(gl_a / np.maximum(gl_c, 1)),
         ((gl_c + ms_c) > 0.5).astype(np.float32), np.log1p(bS), np.log1p(bV), np.log1p(nl), miss.astype(np.float32)]
    return np.stack(f, 1).astype(np.float32)


def iter_tiles(root, year, gdf, cov=False):
    """cov=True: append the 7 raw covariate bands (data/cov/tiles, from cov_stack.py) after the 64 embedding dims"""
    g = gdf.to_crs(4326).reset_index(drop=True)
    for f in sorted(glob.glob(os.path.join(root, 'data', 'aef', str(year), '*', '*.tif'))):
        zone = os.path.basename(os.path.dirname(f)); zn = int(zone[:-1])
        strip = shapely.box(-180 + 6 * (zn - 1), -85, -180 + 6 * zn, 85)
        with rasterio.open(f) as r:
            tb = gpd.GeoSeries([shapely.box(*r.bounds)], crs=r.crs).to_crs(4326).iloc[0].intersection(strip)
            sub = g[g.intersects(tb)]
            if sub.empty: continue
            geoms = sub.geometry.intersection(strip).to_crs(r.crs)
            lab = rasterize(zip(geoms, sub.index + 1), out_shape=(r.height, r.width), transform=r.transform, fill=0, dtype='int32')
            if not lab.any(): continue
            a = r.read()
        sel = (lab > 0) & (a[0] != -128)
        if not sel.any(): continue
        X = dequant(a[:, sel].T)
        if cov:
            cf = os.path.join(root, 'data', 'cov', 'tiles', str(year), zone, os.path.basename(f))
            with rasterio.open(cf) as r: c = r.read()
            X = np.hstack([X, c[:, sel].T.astype(np.float32)])
        yield X, lab[sel] - 1


def collect(root, year, gdf, keep=1.0, seed=0, cov=False):
    """all pixels (or a random fraction `keep`) inside gdf; returns X, uid, pixel weight (1/keep)"""
    rng = np.random.default_rng(seed); Xs, us = [], []
    for X, u in iter_tiles(root, year, gdf, cov=cov):
        if keep < 1: m = rng.random(len(u)) < keep; X, u = X[m], u[m]
        Xs.append(X); us.append(u)
    X, u = np.concatenate(Xs), np.concatenate(us)
    return X, u, np.full(len(u), 1 / keep, np.float32)
