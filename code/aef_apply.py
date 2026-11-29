"""Step 4: apply the population models trained on Rwanda/Uganda/Burundi (aef_train.py) to the DRC health zones.
For each feature set (emb = AlphaEarth embeddings, cov = building/night-light/built-up covariates, both): predicted density
summed over each zone's 160 m pixels, then rescaled to the official regional total (only the distribution between zones is used).
2018 region (data/zone_pop.csv): YEAR 2018 features and model. 2026 region (data/zone_pop_2026.csv): YEAR 2025.
Adds columns ours_embeddings, ours_covariates, ours_combined (re-run after zone_pop.py, which rewrites those tables).
usage: aef_apply.py ROOT
"""
import os, sys, importlib.util
import numpy as np, pandas as pd, geopandas as gpd

R_ = sys.argv[1]; D_ = os.path.join(R_, 'data')
spec = importlib.util.spec_from_file_location('aef_lib', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'aef_lib.py'))
al = importlib.util.module_from_spec(spec); spec.loader.exec_module(al)
Z = gpd.read_file(os.path.join(D_, 'zones/zs2019/RDC_Zone_de_sante_04012019.shp')).set_index('ZSCode')
COLS = {'emb': 'ours_embeddings', 'cov': 'ours_covariates', 'both': 'ours_combined'}

def features(B, m):                                                    # identical to aef_train.features
    Z_ = (B - m['mu']) / m['sd']; q = min(int(m['quad']), Z_.shape[1])
    return np.hstack([Z_, ((Z_ @ m['V'][:, :q]) ** 2 - 1) / np.sqrt(2)]).astype(np.float32) if q else Z_.astype(np.float32)

for table, year in (('zone_pop.csv', 2018), ('zone_pop_2026.csv', 2025)):
    zp = pd.read_csv(os.path.join(D_, table)); n = len(zp); G = Z.loc[zp.ZSCode].reset_index()
    M = {v: dict(np.load(os.path.join(D_, f'aef/model_{year}_{v}.npz'))) for v in COLS}
    sums = {v: np.zeros(n) for v in COLS}; npx = np.zeros(n); miss = 0
    for X, u in al.iter_tiles(R_, year, G, cov=True):
        cov = al.cov_features(X[:, 64:]); miss += cov[:, -1].sum()
        B = {'emb': X[:, :64], 'cov': cov, 'both': np.hstack([X[:, :64], cov])}
        for v, m in M.items():
            nc = len(m['countries']); th = m['th']
            sums[v] += np.bincount(u, np.exp(th[:nc].mean() + features(B[v], m) @ th[nc:]), minlength=n)
        npx += np.bincount(u, minlength=n)
    print(f'{table} (features {year}): {n} zones, {int(npx.sum())} pixels, pixel area / zone area {npx.sum() * al.PIX_KM2 / zp.area_km2.sum():.3f}, '
          f'covariates missing for {miss / npx.sum():.4f}; zones without pixels: {(npx == 0).sum()}')
    off = zp.official_2019.sum()
    for v, col in COLS.items():
        p = sums[v] * al.PIX_KM2; zp[col] = p * off / p.sum()
        print(f'  {col}: unscaled total {p.sum() / 1e6:.1f} M (official {off / 1e6:.1f} M) -> rescaled')
    zp.to_csv(os.path.join(D_, table), index=False)
    srcs = [c for c in zp.columns if c.startswith(('official', 'worldpop', 'ghs', 'meta', 'ours'))]
    L = np.log(zp[srcs].clip(lower=1)); L = L - L.mean()                                  # compare shares (totals differ)
    sd = pd.DataFrame({a: {b: (L[a] - L[b]).std() for b in srcs} for a in srcs})
    print('  SD of log ratio of zone shares between maps (0.1 ~ 10% typical disagreement):')
    print(sd.loc[list(COLS.values())].round(2).to_string(), '\n')
