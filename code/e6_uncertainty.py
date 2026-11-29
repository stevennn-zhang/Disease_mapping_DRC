"""E6: uncertainty of the map and structure comparisons.
(a) Zone bootstrap (B=2000) of per-zone log-likelihoods (data/e4/zones_{r}_{s}.csv), parameters held at the full-data fit:
    90% interval of each map's log-likelihood minus the best map's; probability each map ranks first; structure gains
    (best map of S1/S2/S3 minus S0) with intervals; map effect (best - worst map, best - equal) per structure.
(b) Refit bootstrap (B=REFIT, structure S0): zones resampled with replacement as likelihood weights, every map refitted;
    checks whether holding parameters fixed in (a) understates the uncertainty.
(c) Phone test (e5) bootstrap: destination zones resampled, gravity refitted per map; interval of each map's cross-entropy minus
    the official map's, and probability of being best.
usage: [REFIT=30] [WORKERS=4] e6_uncertainty.py ROOT -> data/e6_uncertainty.log (stdout), data/e6_boot.json
"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import sys, json, importlib.util, multiprocessing as mp
import numpy as np, pandas as pd
from scipy.optimize import minimize

R_ = sys.argv[1]; D_ = os.path.join(R_, 'data'); B = 2000; REFIT = int(os.environ.get('REFIT', 30)); WORKERS = int(os.environ.get('WORKERS', 4))
rng = np.random.default_rng(11); STRUCTS = ['S0', 'S1', 'S2', 'S3']; OUT = {}
def load(n):
    s = importlib.util.spec_from_file_location(n, os.path.join(os.path.dirname(os.path.abspath(__file__)), n + '.py'))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
q = lambda v: f'{np.median(v):+6.1f} [{np.percentile(v, 5):+6.1f}, {np.percentile(v, 95):+6.1f}]'

# ---------- (a) zone bootstrap ----------
for r in ('2018', '2026'):
    Z = {s: pd.read_csv(os.path.join(D_, 'e4', f'zones_{r}_{s}.csv')) for s in STRUCTS}
    maps = [c[3:] for c in Z['S0'].columns if c.startswith('ll_') and c != 'll_equal']; n = len(Z['S0'])
    idx = rng.integers(0, n, (B, n)); cntw = np.stack([np.bincount(i, minlength=n) for i in idx])      # B x n zone weights
    print(f'=============== {r} ({n} zones) — (a) zone bootstrap, B={B}; median [90% interval] ===============')
    OUT[r] = {}
    for s in STRUCTS:
        LL = {m: Z[s][f'll_{m}'].values for m in maps + ['equal']}; best = max(maps, key=lambda m: LL[m].sum())
        bt = {m: cntw @ LL[m] for m in maps + ['equal']}; M_ = np.stack([bt[m] for m in maps])
        pbest = {m: float((M_.argmax(0) == i).mean()) for i, m in enumerate(maps)}
        print(f'  {s}: log-likelihood minus best map ({best}); P(ranked first)')
        OUT[r][s] = {}
        for m in maps + ['equal']:
            d = bt[m] - bt[best]; OUT[r][s][m] = [float(np.median(d)), float(np.percentile(d, 5)), float(np.percentile(d, 95)), pbest.get(m, 0.0)]
            print(f'    {m:<26} {q(d)}   P(first) {pbest.get(m, 0):.2f}')
        worst = min(maps, key=lambda m: LL[m].sum())
        OUT[r][s]['_map_effect'] = [float(x) for x in (np.median(bt[best] - bt[worst]), np.percentile(bt[best] - bt[worst], 5), np.percentile(bt[best] - bt[worst], 95))]
        OUT[r][s]['_none_effect'] = [float(x) for x in (np.median(bt[best] - bt['equal']), np.percentile(bt[best] - bt['equal'], 5), np.percentile(bt[best] - bt['equal'], 95))]
        print(f'    map effect (best - worst map, {worst}): {q(bt[best] - bt[worst])};  best map - equal: {q(bt[best] - bt["equal"])}')
    b0 = max(maps, key=lambda m: Z['S0'][f'll_{m}'].sum()); base = cntw @ Z['S0'][f'll_{b0}'].values
    for s in STRUCTS[1:]:
        bs = max(maps, key=lambda m: Z[s][f'll_{m}'].sum()); d = cntw @ Z[s][f'll_{bs}'].values - base
        OUT[r][s]['_structure_gain'] = [float(np.median(d)), float(np.percentile(d, 5)), float(np.percentile(d, 95))]
        print(f'  structure gain {s} vs S0 (best maps): {q(d)}  P(>0) {(d > 0).mean():.2f}')

# ---------- (c) phone test bootstrap ----------
dl, sm = load('data_loader'), load('seir_model')
X = dl.load(R_, region='2026', dist='road'); zp, tau, nz = X['zp'], X['dist'], X['n']; SRC = X['SRC']; G = sm.phone_groups(R_, zp)
def pred(N, a, D, g, kernel):
    out = []
    for oi, qq, _ in G:
        K = np.exp(-tau[:, oi] / D) if kernel == 'exp' else (1 + tau[:, oi] / D) ** (-g)
        w = N[oi] / N[oi].sum(); s_ = ((N / N.mean())[:, None] ** a * K) @ w; s_[oi] = 0; out.append(s_ / s_.sum())
    return out
def xent(P, W): return -sum(((wq := w * qq / (w * qq).sum()) * np.log(p + 1e-12)).sum() for (oi, qq, _), p, w in zip(G, P, W))
def fitp(N, kernel, W, x0):
    f = lambda th: xent(pred(N, th[0], np.exp(th[1]), np.exp(th[2]), kernel), W)
    return minimize(f, x0, method='L-BFGS-B', bounds=[(-1, 3), (np.log(5), np.log(5000)), (np.log(0.3), np.log(8))])
print(f'\n=============== (c) phone test, destination zones resampled (B=200) ===============')
OUT['phone'] = {}
for kernel in ('exp', 'power'):
    Ns = {m: (np.full(nz, zp[SRC].values.mean()) if m == 'equal' else zp[m].values.astype(float)) for m in SRC + ['equal']}
    W1 = [np.ones(nz)] * len(G); x0 = {}
    for m in Ns:
        best = min((fitp(Ns[m], kernel, W1, [a0, d0, np.log(2)]) for a0 in (0.3, 1.0) for d0 in (np.log(60), np.log(300))), key=lambda r_: r_.fun)
        x0[m] = best.x
    bs = {m: [] for m in Ns}
    for b in range(200):
        W = [np.bincount(rng.integers(0, nz, nz), minlength=nz).astype(float) for _ in G]
        for m in Ns: bs[m].append(fitp(Ns[m], kernel, W, x0[m]).fun)
    A = np.array([bs[m] for m in Ns]); names = list(Ns)
    ref = A[names.index('official_2019')]; pb = (A[:-1].argmin(0)[None, :] == np.arange(len(names) - 1)[:, None]).mean(1)
    print(f'  kernel={kernel}: cross-entropy minus official (x1000; >0 = worse than official); P(best map)')
    OUT['phone'][kernel] = {}
    for i, m in enumerate(names):
        d = 1000 * (A[i] - ref); OUT['phone'][kernel][m] = [float(np.median(d)), float(np.percentile(d, 5)), float(np.percentile(d, 95)), float(pb[i]) if i < len(pb) else 0.0]
        print(f'    {m:<26} {q(d)}   P(best) {pb[i] if i < len(pb) else 0:.2f}')

# ---------- (b) refit bootstrap (S0) ----------
MOD, DATA = {}, {}
for r in ('2018', '2026'):
    DATA[r] = dl.load(R_, region=r, dist='road'); MOD[r] = sm.Model(DATA[r])
FITS = {r: json.load(open(os.path.join(D_, 'e4', f'fits_{r}_S0.json'))) for r in MOD}
def pops(r, m):
    zp_ = DATA[r]['zp']; return np.full(len(zp_), zp_[DATA[r]['SRC']].values.mean()) if m == 'equal' else zp_[m].values.astype(float)
def refit(job):
    r, m, b, w = job; M = MOD[r]; N = pops(r, m)
    res = minimize(lambda p: -(w * M.zone_ll(p, N)).sum(), np.array(FITS[r][m][1:]), method='L-BFGS-B', bounds=M.bounds())
    return r, m, b, -res.fun
if REFIT > 0 and __name__ == '__main__':
    jobs = []
    for r in MOD:
        n = MOD[r].n
        for b in range(REFIT):
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
            jobs += [(r, m, b, w) for m in DATA[r]['SRC'] + ['equal']]
    res = {}
    with mp.get_context('fork').Pool(WORKERS) as pool:
        for r, m, b, ll in pool.imap_unordered(refit, jobs): res[(r, m, b)] = ll
    print(f'\n=============== (b) refit bootstrap, S0, B={REFIT} (each map refitted on resampled zones) ===============')
    OUT['refit'] = {}
    for r in MOD:
        maps = DATA[r]['SRC']; best = max(maps, key=lambda m: FITS[r][m][0]); OUT['refit'][r] = {}
        A = np.array([[res[(r, m, b)] for b in range(REFIT)] for m in maps]); pb = (A.argmax(0)[None, :] == np.arange(len(maps))[:, None]).mean(1)
        print(f'  {r}: log-likelihood minus {best} (refitted); P(first)')
        for i, m in enumerate(maps + ['equal']):
            d = np.array([res[(r, m, b)] - res[(r, best, b)] for b in range(REFIT)])
            OUT['refit'][r][m] = [float(np.median(d)), float(np.percentile(d, 5)), float(np.percentile(d, 95)), float(pb[i]) if i < len(maps) else 0.0]
            print(f'    {m:<26} {q(d)}   P(first) {pb[i] if i < len(maps) else 0:.2f}')
json.dump(OUT, open(os.path.join(D_, 'e6_boot.json'), 'w'), indent=1)
print('\nsaved data/e6_boot.json')
