"""E9 (follow-up to e8, not pre-specified): carry the gravity-phone mixture into the SEIR model.
S4 = S2 (power kernel, population-weighted importations) with the cohorts' outflow = (1 - w) gravity + w phone, w fitted
(S2 is w = 0, S3 is w = 1). Fits for every map in both outbreaks; compared with S0 and S2 (e4 fits) on the whole likelihood and
the invasion slice (zone-days up to the first case), zone bootstrap (B = 4000); LR test S4 vs S2 (nested, 1 df, boundary).
usage: [WORKERS=10] e9_mix_seir.py ROOT -> data/e4/fits_{r}_S4.json, stdout (data/e9_mix_seir.log)
"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import sys, json, importlib.util, multiprocessing as mp
import numpy as np
from scipy.stats import chi2
R_ = sys.argv[1]; D_ = os.path.join(R_, 'data'); WORKERS = int(os.environ.get('WORKERS', 10))
def load(n):
    s = importlib.util.spec_from_file_location(n, os.path.join(os.path.dirname(os.path.abspath(__file__)), n + '.py'))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
dl, sm = load('data_loader'), load('seir_model')
STR = {'S0': ('exp', 'uniform', 'gravity'), 'S2': ('power', 'pop', 'gravity'), 'S4': ('power', 'pop', 'mix')}
DATA = {r: dl.load(R_, region=r, dist='road') for r in ('2018', '2026')}
MOD = {(r, s): sm.Model(DATA[r], kernel=k, importation=i, mob=m, root=R_) for r in DATA for s, (k, i, m) in STR.items()}
MAPS = DATA['2018']['SRC']

def job(j):
    r, q = j; M = MOD[(r, 'S4')]; N = DATA[r]['zp'][q].values.astype(float)
    x2 = np.array(json.load(open(os.path.join(D_, 'e4', f'fits_{r}_S2.json')))[q][1:])
    x3 = np.array(json.load(open(os.path.join(D_, 'e4', f'fits_{r}_S3.json')))[q][1:])
    best = M.fit(N)
    from scipy.optimize import minimize
    for st in (np.r_[x2, -4], np.r_[x2, 0], np.r_[x3, 4]):
        rr = minimize(M.nll, st, args=(N,), method='L-BFGS-B', bounds=M.bounds())
        if rr.fun < best.fun: best = rr
    return j, best.x, -best.fun

if __name__ == '__main__':
    with mp.get_context('fork').Pool(WORKERS) as pool: FIT = {j: (x, ll) for j, x, ll in pool.imap_unordered(job, [(r, q) for r in DATA for q in MAPS])}
    rng = np.random.default_rng(3)
    for r in ('2026', '2018'):
        X = DATA[r]; n = X['n']; d = X['daily']; first = np.where(d.sum(1) > 0, (d > 0).argmax(1), d.shape[1])
        mask = (np.arange(d.shape[1])[None, :] <= first[:, None]).astype(float)
        Wb = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(4000)])
        E4 = {s: json.load(open(os.path.join(D_, 'e4', f'fits_{r}_{s}.json'))) for s in ('S0', 'S2')}
        top = max(FIT[(r, q)][1] for q in MAPS)
        json.dump({q: [FIT[(r, q)][1] - top] + list(map(float, FIT[(r, q)][0])) for q in MAPS}, open(os.path.join(D_, 'e4', f'fits_{r}_S4.json'), 'w'))
        print(f'=============== {r} outbreak ===============')
        print(f'  {"map":<28}{"w":>6}{"S4-S2":>8}{"LR p":>9}{"S4-S0 whole":>13}{"90% interval":>18}{"P<=0":>7}{"S4-S0 invasion":>16}{"90% interval":>18}{"P<=0":>7}')
        for q in MAPS:
            N = X['zp'][q].values.astype(float); x4 = FIT[(r, q)][0]; M4 = MOD[(r, 'S4')]
            z4 = M4.zone_ll(x4, N); zs = {s: MOD[(r, s)].zone_ll(np.array(E4[s][q][1:]), N) for s in E4}
            W8 = M4.W8
            def inv(M, x):
                M.W8 = W8 * mask; v = M.zone_ll(x, N); M.W8 = W8; return v
            i4 = inv(M4, x4); i0 = inv(MOD[(r, 'S0')], np.array(E4['S0'][q][1:]))
            LR = max(2 * (z4.sum() - zs['S2'].sum()), 0); p = 0.5 * chi2.sf(LR, 1)
            w = M4.unpack(x4)['w']; dW = z4 - zs['S0']; dI = i4 - i0; bW, bI = Wb @ dW, Wb @ dI
            print(f'  {q:<28}{w:>6.2f}{z4.sum() - zs["S2"].sum():>+8.1f}{p:>9.1e}{dW.sum():>+13.1f}   [{np.percentile(bW, 5):+6.1f}, {np.percentile(bW, 95):+6.1f}]{(bW <= 0).mean():>7.3f}'
                  f'{dI.sum():>+16.1f}   [{np.percentile(bI, 5):+6.1f}, {np.percentile(bI, 95):+6.1f}]{(bI <= 0).mean():>7.3f}')
        print()
