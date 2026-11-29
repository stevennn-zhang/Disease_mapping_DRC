"""Step 3: learn population density on census-based small areas of Rwanda, Uganda and Burundi (data/aef/labels.gpkg),
with features of one year (YEAR=2018 for the 2018 outbreak, 2025 for 2026). Three feature sets:
  emb  = AlphaEarth embeddings (64-d)
  cov  = WorldPop Global2 covariates: Google/Microsoft building count and area, mean building size, any building,
         built-up surface and volume, night lights (aef_lib.cov_features; stacked by cov_stack.py)
  both = emb + cov
Pixel model (learning from aggregates): log density of 160 m pixel p in country c = b_c + w . z(x_p), z = standardised features
(+ squares of the top principal components). Unit population = pixel area x sum_p exp(.). Fit: least squares on log unit
population + ridge penalty. b_c absorbs differences in level between countries' projections (irrelevant in DRC: maps are
rescaled to the official regional total). Uganda pixels subsampled 1/8 (reweighted).
Validation, units rescaled to their CV-group total (= shares within a region):
  leave one COUNTRY out (transfer to an unseen country; picks each feature set's settings), then
  leave one CV group out (Rwanda districts; spatial clusters of Uganda districts / Burundi communes) for the chosen settings.
Baselines: WorldPop constrained 2020, GHS-POP 2020 (both built with these countries' census data, so favoured), area only.
usage: [YEAR=2018|2025] [WORKERS=4] aef_train.py ROOT -> stdout, data/aef/cv_{YEAR}.csv, data/aef/model_{YEAR}_{emb,cov,both}.npz
"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import sys, glob, importlib.util, shapely
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.features import rasterize
from rasterio.merge import merge
from rasterio.windows import from_bounds
from scipy.optimize import minimize

R_ = sys.argv[1]; D_ = os.path.join(R_, 'data'); YEAR = int(os.environ.get('YEAR', 2025)); WORKERS = int(os.environ.get('WORKERS', 4))
spec = importlib.util.spec_from_file_location('aef_lib', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'aef_lib.py'))
al = importlib.util.module_from_spec(spec); spec.loader.exec_module(al)

S = gpd.read_file(os.path.join(D_, 'aef/labels.gpkg')); n = len(S)
C = sorted(S.country.unique()); ci = S.country.map({c: i for i, c in enumerate(C)}).values; NC = len(C)
grp = S.group.values; logpop = np.log(S['pop'].values)
Xs, us, ws = [], [], []
for c in C:
    idx = np.where(S.country == c)[0]
    X, u, w = al.collect(R_, YEAR, S.iloc[idx], keep=0.125 if c == 'UGA' else 1.0, cov=True)
    Xs.append(X); us.append(idx[u]); ws.append(w)
X, u, pw = np.concatenate(Xs), np.concatenate(us), np.concatenate(ws); del Xs
cnt = np.bincount(u, pw, minlength=n); assert (cnt > 0).all()
COV = al.cov_features(X[:, 64:]); EMB = X[:, :64]; del X
FEATS = {'emb': EMB, 'cov': COV, 'both': np.hstack([EMB, COV])}
print(f'YEAR={YEAR}; {n} units ({", ".join(f"{c} {(S.country == c).sum()}" for c in C)}); {len(u)} pixels; '
      f'pixel area / polygon area {cnt.sum() * al.PIX_KM2 / S.area_km2.sum():.3f}; covariates missing for {COV[:, -1].mean():.4f} of pixels', flush=True)

# ---------- baselines ----------
def zonal(ds, G, up=1):
    zz = G.to_crs(ds.crs); win = from_bounds(*zz.total_bounds, ds.transform).round_offsets().round_lengths()
    a = ds.read(1, window=win, masked=True, boundless=True).filled(0).astype('float64'); a[a < 0] = 0; tf = ds.window_transform(win)
    if up > 1: a = np.kron(a, np.ones((up, up))) / up ** 2; tf = tf * rasterio.Affine.scale(1 / up)
    lab = rasterize(zip(zz.geometry, np.arange(1, len(G) + 1)), out_shape=a.shape, transform=tf, fill=0, dtype='int32')
    return np.bincount(lab.ravel(), weights=a.ravel(), minlength=len(G) + 1)[1:]
base = {'worldpop_constrained': np.full(n, np.nan), 'ghs_pop': np.full(n, np.nan)}
for c, f in (('RWA', 'rwanda'), ('UGA', 'uga'), ('BDI', 'bdi')):
    idx = np.where(S.country == c)[0]; p = os.path.join(D_, f, 'worldpop_constrained_2020.tif')
    if os.path.exists(p): base['worldpop_constrained'][idx] = zonal(rasterio.open(p), S.iloc[idx])
tiles = sorted(glob.glob(os.path.join(D_, 'pop/ghs/*.tif'))); mos, tf = merge([rasterio.open(t) for t in tiles])
prof = rasterio.open(tiles[0]).profile; prof.update(height=mos.shape[1], width=mos.shape[2], transform=tf)
with rasterio.MemoryFile() as mf:
    with mf.open(**prof) as ds: ds.write(mos)
    ghs = zonal(mf.open(), S, up=10); tb = gpd.GeoSeries([shapely.box(*mf.open().bounds)], crs=mf.open().crs).to_crs(4326).iloc[0]
inside = S.within(tb).values; base['ghs_pop'][inside] = ghs[inside]
base['area_only'] = S.area_km2.values

# ---------- model ----------
def stats(B):
    s = B[::7]; mu, sd = s.mean(0), s.std(0) + 1e-6
    return dict(mu=mu, sd=sd, V=np.linalg.svd((s - mu) / sd, full_matrices=False)[2].T)

def features(B, st, quad):
    Z = (B - st['mu']) / st['sd']; q = min(quad, Z.shape[1])
    return np.hstack([Z, ((Z @ st['V'][:, :q]) ** 2 - 1) / np.sqrt(2)]).astype(np.float32) if q else Z.astype(np.float32)

rng = np.random.default_rng(0); KEEP = 400                                      # fit on <= 400 random pixels per unit, reweighted
order = rng.permutation(len(u)); su = u[order]; srt = order[np.argsort(su, kind='stable')]
first = np.r_[0, np.flatnonzero(np.diff(u[srt])) + 1]; pos = np.arange(len(u)) - np.repeat(first, np.diff(np.r_[first, len(u)]))
samp = np.zeros(len(u), bool); samp[srt[pos < KEEP]] = True
wsamp = pw * (cnt / np.bincount(u[samp], pw[samp], minlength=n))[u]

def fit(F, lam, tr, idx=None):
    """F: features of the pixels idx (default: all pixels); fitted on the sampled pixels of units tr"""
    idx = np.arange(len(u)) if idx is None else idx
    m = samp[idx] & np.isin(u[idx], tr); F_, u_, w_ = F[m], u[idx][m], wsamp[idx][m]; c_ = ci[u_]
    def f(th):
        g = th[c_] + F_ @ th[NC:]; mx = g.max(); e = w_ * np.exp(g - mx)
        Ssum = np.bincount(u_, e, minlength=n); r = np.log(Ssum[tr]) + mx + np.log(al.PIX_KM2) - logpop[tr]
        rr = np.zeros(n); rr[tr] = 2 * r / Ssum[tr]; cw = rr[u_] * e
        return r @ r + lam * th[NC:] @ th[NC:], np.r_[np.bincount(c_, cw, minlength=NC), F_.T @ cw + 2 * lam * th[NC:]]
    th0 = np.r_[np.full(NC, np.log(np.exp(logpop[tr]).sum() / (w_.sum() * al.PIX_KM2))), np.zeros(F.shape[1])]
    return minimize(f, th0, jac=True, method='L-BFGS-B', options=dict(maxiter=3000)).x

def predict(th, F, idx=None):
    idx = np.arange(len(u)) if idx is None else idx
    return np.bincount(u[idx], pw[idx] * np.exp(th[:NC][ci[u[idx]]] + F @ th[NC:]), minlength=n) * al.PIX_KM2

def metrics(p, idx):
    q = np.clip(p, 1, None); q = q * pd.Series(S['pop'].values).groupby(grp).transform('sum').values / pd.Series(q).groupby(grp).transform('sum').values
    e = np.log(q[idx]) - logpop[idx]; dev = logpop[idx] - pd.Series(logpop).groupby(grp).transform('mean').values[idx]
    return np.median(np.abs(e)), 1 - (e @ e) / (dev @ dev)

def score(v):
    row = {}
    for c in C + ['all']:
        idx = np.where((S.country == c) if c != 'all' else np.ones(n, bool))[0]; idx = idx[np.isfinite(v[idx])]
        if len(idx) < 0.9 * ((S.country == c).sum() if c != 'all' else n): row[f'{c} medAE'] = row[f'{c} R2'] = np.nan; continue
        row[f'{c} medAE'], row[f'{c} R2'] = metrics(np.where(np.isfinite(v), v, 1.0), idx)
    return row

_CV = {}
def _fold(g_):
    B, quad, lam, groups = _CV['args']
    te = np.where(groups == g_)[0]; tr = np.where(groups != g_)[0]
    idx = np.where((samp & np.isin(u, tr)) | np.isin(u, te))[0]                     # features only where needed
    st = stats(B[samp & np.isin(u, tr)]); F = features(B[idx], st, quad); th = fit(F, lam, tr, idx)
    if (groups == S.country.values).all(): th[C.index(g_)] = th[[C.index(k) for k in C if k != g_]].mean()
    return te, predict(th, F, idx)[te]

def cv(B, quad, lam, groups):
    import multiprocessing as mp
    _CV['args'] = (B, quad, lam, groups); P = np.zeros(n); G_ = sorted(set(groups))
    with mp.get_context('fork').Pool(min(WORKERS, len(G_))) as pool:
        for te, v in pool.imap_unordered(_fold, G_): P[te] = v
    return P

configs = [('linear', 0, 1.0), ('+quad16', 16, 3.0), ('+quad16', 16, 10.0)]
rows, preds, chosen = [], {}, {}
for vname, B in FEATS.items():
    best = None
    for cname, quad, lam in configs:
        P = cv(B, quad, lam, S.country.values); r = score(P); lab = f'{vname}: {cname} lambda={lam:g}'
        rows.append(dict(model=lab + ' | country out', **r)); preds[lab + ' | country out'] = P
        if best is None or r['all medAE'] < best[0]: best = (r['all medAE'], cname, quad, lam)
    _, cname, quad, lam = best; chosen[vname] = (quad, lam); lab = f'{vname}: {cname} lambda={lam:g}'
    P = cv(B, quad, lam, grp); rows.append(dict(model=lab + ' | group out', **score(P))); preds[lab + ' | group out'] = P
    print(f'  {vname} done (chosen {lab})', flush=True)
for k, v in base.items(): rows.append(dict(model=k + ' (not held out)', **score(v))); preds[k + ' (not held out)'] = v
res = pd.DataFrame(rows).set_index('model'); pd.set_option('display.width', 250)
print('\nunits rescaled to CV-group totals; medAE = median |log(pred/census)|; R2 of log population vs "every unit = group mean":')
print(res.round(3).to_string())
pd.DataFrame(preds).assign(unit=S.unit.values, country=S.country.values, group=grp, census=S['pop'].values).to_csv(os.path.join(D_, f'aef/cv_{YEAR}.csv'), index=False)

# ---------- final models on all units ----------
print()
for vname, B in FEATS.items():
    quad, lam = chosen[vname]; st = stats(B[samp]); th = fit(features(B, st, quad), lam, np.arange(n))
    np.savez(os.path.join(D_, f'aef/model_{YEAR}_{vname}.npz'), th=th, quad=quad, lam=lam, countries=np.array(C), version=vname, **st)
    msg = ''
    if vname == 'cov':
        w = th[NC:NC + COV.shape[1]] / st['sd']; msg = '; linear coefficients per unit of feature: ' + ', '.join(f'{k} {v:+.2f}' for k, v in zip(al.COV_NAMES, w))
    print(f'final {vname} model (quad={quad}, lambda={lam:g}) -> data/aef/model_{YEAR}_{vname}.npz{msg}')
