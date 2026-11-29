"""E4: are the population-map conclusions robust to the model structure, and do better structures fix the model's own errors?
Structures (seir_model.Model):
  S0 exp kernel, uniform importations, gravity mobility   (= e2/e3)
  S1 power-law kernel, uniform importations, gravity
  S2 power-law kernel, population-weighted importations, gravity
  S3 power-law kernel, population-weighted importations, phone mobility for the two Flowminder origin cohorts
     (2026 CDRs; used as a proxy for 2018 too: the North Kivu cohort = Katwa, Beni, Butembo, the 2018 epicentre)
For each outbreak x structure x population map: maximum-likelihood fit; then 300 forward simulations from the first 14 days
(S0/S1: no background importations, as e3; S2/S3: fitted population-weighted importations kept, as part of the structure).
Parallel over (outbreak, structure, map) with WORKERS processes.
usage: [WORKERS=9] [NSIM=300] e4_structures.py ROOT -> data/e4/*, stdout summary
"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import sys, json, time, importlib.util, multiprocessing as mp
import numpy as np, pandas as pd, geopandas as gpd
from scipy.stats import spearmanr

R_ = sys.argv[1]; OUT = os.path.join(R_, 'data', 'e4'); os.makedirs(OUT, exist_ok=True)
WORKERS, NSIM, H = int(os.environ.get('WORKERS', 9)), int(os.environ.get('NSIM', 300)), 120
def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), name + '.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
dl, sm = load('data_loader'), load('seir_model')
STRUCT = {'S0': ('exp', 'uniform', 'gravity'), 'S1': ('power', 'uniform', 'gravity'),
          'S2': ('power', 'pop', 'gravity'), 'S3': ('power', 'pop', 'phone')}
DATA, MOD = {}, {}
for r in ('2018', '2026'):
    DATA[r] = dl.load(R_, region=r, dist='road')
    for s, (k, im, mo) in STRUCT.items(): MOD[(r, s)] = sm.Model(DATA[r], kernel=k, importation=im, mob=mo, root=R_)

def pops(r, src):
    zp = DATA[r]['zp']; return np.full(len(zp), zp[DATA[r]['SRC']].values.mean()) if src == 'equal' else zp[src].values.astype(float)

def do_fit(job):
    r, s, src = job; t = time.time(); M = MOD[(r, s)]; res = M.fit(pops(r, src))
    return job, res.x, -res.fun, time.time() - t

def do_sim(job):
    r, s, src, x = job; M = MOD[(r, s)]
    hit, cH, cT = M.simulate(np.array(x), pops(r, src), NSIM, H=H, seed=hash((r, s, src)) % 2 ** 31)
    return (r, s, src), hit.mean(0), np.median(cH, 0), np.median(cT, 0)

if __name__ == '__main__':
    ctx = mp.get_context('fork'); t0 = time.time()
    jobs = [(r, s, src) for r in DATA for s in STRUCT for src in DATA[r]['SRC'] + ['equal']]
    print(f'{len(jobs)} fits on {WORKERS} workers; maps: {DATA["2018"]["SRC"]}', flush=True)
    FIT = {}
    with ctx.Pool(WORKERS) as pool:
        for job, x, ll, dt in pool.imap_unordered(do_fit, jobs):
            FIT[job] = (x, ll)
    print(f'fits done in {time.time() - t0:.0f}s', flush=True)
    for r in DATA:
        for s in STRUCT:
            SRC = DATA[r]['SRC']; top = max(FIT[(r, s, q)][1] for q in SRC)
            json.dump({q: [FIT[(r, s, q)][1] - top] + list(map(float, FIT[(r, s, q)][0])) for q in SRC + ['equal']},
                      open(os.path.join(OUT, f'fits_{r}_{s}.json'), 'w'))
    sjobs = [(r, s, q, FIT[(r, s, q)][0]) for r in DATA for s in STRUCT for q in DATA[r]['SRC']]
    SIM = {}
    with ctx.Pool(WORKERS) as pool:
        for key, p, cH, cT in pool.imap_unordered(do_sim, sjobs): SIM[key] = (p, cH, cT)
    print(f'simulations done in {time.time() - t0:.0f}s\n', flush=True)

    ZS = gpd.read_file(os.path.join(R_, 'data/zones/zs2019/RDC_Zone_de_sante_04012019.shp')).set_index('ZSCode')
    for r in DATA:
        X = DATA[r]; zp, daily, SRC = X['zp'], X['daily'], X['SRC']
        lon = ZS.loc[zp.ZSCode].to_crs(4326).geometry.representative_point().x.values
        obsT = daily.sum(1); obsH = daily[:, :14 + H + 1].sum(1); seed = daily[:, :14].sum(1) > 0
        hitH = (obsH > 0) & ~seed; west = (lon < 27) & (obsT > 0)
        print(f'=============== {r} outbreak ({X["n"]} zones, {obsT.sum():.0f} cases) ===============')
        ll0 = {q: FIT[(r, 'S0', q)][1] for q in SRC + ['equal']}
        print('(1) fit of each structure (best map): log-likelihood and AIC relative to S0')
        for s in STRUCT:
            M = MOD[(r, s)]; b = max(SRC, key=lambda q: FIT[(r, s, q)][1]); ll = FIT[(r, s, b)][1]; b0 = max(SRC, key=lambda q: ll0[q])
            pr = M.unpack(np.array(FIT[(r, s, b)][0]))
            extra = ', '.join(f'{k}={pr[k]:.2f}' for k in ('g', 'b') if k in pr)
            print(f'  {s} {"/".join(STRUCT[s]):<24} best map {b:<26} logL {ll - ll0[b0]:+7.1f}  AIC {2 * M.npar - 2 * ll - (2 * MOD[(r, "S0")].npar - 2 * ll0[b0]):+7.1f}'
                  f'   m={pr["m"]:.3f} a={pr["a"]:.2f} D={pr["D"]:.0f} {extra}')
        print('(2) log-likelihood of each map relative to the best map, by structure:')
        tab = pd.DataFrame({s: {q: FIT[(r, s, q)][1] - max(FIT[(r, s, x)][1] for x in SRC) for q in SRC + ['equal']} for s in STRUCT})
        print(tab.round(1).to_string())
        rk = tab.loc[SRC].rank(ascending=False)
        print('    rank agreement with S0 (Spearman over maps): ' + ', '.join(f'{s} {spearmanr(rk.S0, rk[s])[0]:.2f}' for s in STRUCT if s != 'S0'))
        print(f'(3) forecasts from the first 14 days ({NSIM} simulations): rank correlation of predicted vs observed cases per zone '
              f'(whole outbreak; range over maps), typical error, total; P(cases within {H} d) for zones hit / not hit; '
              f'{west.sum()} western zones (<27E) with cases: mean P; zones whose P differs > 0.2 between maps')
        rows = []
        for s in STRUCT:
            rc = [spearmanr(SIM[(r, s, q)][2], obsT)[0] for q in SRC]
            err = [np.exp(np.median(np.abs(np.log((SIM[(r, s, q)][2] + 1) / (obsT + 1)))[(SIM[(r, s, q)][2] >= 1) | (obsT >= 1)])) for q in SRC]
            tot = [SIM[(r, s, q)][2].sum() for q in SRC]; P = np.array([SIM[(r, s, q)][0] for q in SRC])
            ph = P[:, hitH].mean(); pn = P[:, (~seed) & (obsH == 0)].mean(); pw = P[:, west].mean() if west.any() else np.nan
            spread = ((P.max(0) - P.min(0))[~seed] > 0.2).sum()
            print(f'  {s}: rho {min(rc):.2f}-{max(rc):.2f}  error x{min(err):.1f}-{max(err):.1f}  total {min(tot):.0f}-{max(tot):.0f} (obs {obsT.sum():.0f})  '
                  f'P hit {ph:.2f} / not hit {pn:.2f}  west {pw:.3f}  zones differing >0.2: {spread}')
            z = zp[['Nom', 'ZSCode']].copy(); z['obsT'], z['obsH'], z['seeded'], z['lon'] = obsT, obsH, seed, lon
            for q in SRC:
                z[f'p_{q}'], z[f'cH_{q}'], z[f'cT_{q}'] = SIM[(r, s, q)][0], SIM[(r, s, q)][1], SIM[(r, s, q)][2]
                z[f'll_{q}'] = MOD[(r, s)].zone_ll(np.array(FIT[(r, s, q)][0]), pops(r, q))
            z[f'll_equal'] = MOD[(r, s)].zone_ll(np.array(FIT[(r, s, 'equal')][0]), pops(r, 'equal'))
            z.to_csv(os.path.join(OUT, f'zones_{r}_{s}.csv'), index=False)
        print()
    print(f'total {time.time() - t0:.0f}s')
