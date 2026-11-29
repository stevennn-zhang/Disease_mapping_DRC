"""E7: does combining the population maps beat any single map? Can the maps be combined into a 'winner'?
Candidates (each used as the population input of the SEIR model, rescaled to the official regional total; structures S0 and S3):
  geo_mean / arith_mean / median : of the maps' zone shares (no fitted weights)
  combo_insample   : weighted geometric mean, weights (softmax) fitted jointly with the model on the same outbreak (K-1 extra
                     parameters; AIC reported) — optimistic
  combo_cross      : weights fitted on the OTHER outbreak, then fixed (honest test of a learned combination)
  combo_phone      : weights fitted to phone mobility (Flowminder destination shares, power-law gravity) — no case data
  winner_other     : the single map that fitted the other outbreak best (honest test of 'pick a winner')
Scores: log-likelihood vs the best single map (in-sample, so biased in favour of single maps) with zone-bootstrap P(better);
forecasts (300 simulations from the first 14 days): rank correlation of predicted vs observed cases per zone, Brier score of
P(cases within 120 d) for zones without cases in the first 14 days. Forecast averaging across single maps (equal weights) too.
usage: [WORKERS=4] [NSIM=300] e7_ensemble.py ROOT -> stdout (data/e7_ensemble.log), data/e7/*
"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import sys, json, importlib.util, multiprocessing as mp, time
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

R_ = sys.argv[1]; D_ = os.path.join(R_, 'data'); OUT = os.path.join(D_, 'e7'); os.makedirs(OUT, exist_ok=True)
WORKERS, NSIM, H = int(os.environ.get('WORKERS', 4)), int(os.environ.get('NSIM', 300)), 120
def load(n):
    s = importlib.util.spec_from_file_location(n, os.path.join(os.path.dirname(os.path.abspath(__file__)), n + '.py'))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
dl, sm = load('data_loader'), load('seir_model')
REG = ('2018', '2026'); STR = {'S0': ('exp', 'uniform', 'gravity'), 'S3': ('power', 'pop', 'phone')}
DATA = {r: dl.load(R_, region=r, dist='road') for r in REG}
SRC = [s for s in DATA['2018']['SRC'] if not s.startswith('ours')]                       # existing maps (learned maps added later)
MOD = {(r, s): sm.Model(DATA[r], kernel=k, importation=i, mob=m, root=R_) for r in REG for s, (k, i, m) in STR.items()}
K = len(SRC)

def shares(r): zp = DATA[r]['zp']; S = np.stack([zp[m].values / zp[m].sum() for m in SRC], 1); return S
def to_pop(r, sh): zp = DATA[r]['zp']; return sh / sh.sum() * zp.official_2019.sum()
def combo(r, w): return to_pop(r, np.exp(np.log(shares(r)) @ w))
def softmax(z): e = np.exp(z - z.max()); return e / e.sum()
CAND0 = {}
for r in REG:
    S = shares(r); CAND0[r] = {m: DATA[r]['zp'][m].values.astype(float) for m in SRC}
    CAND0[r].update(geo_mean=to_pop(r, np.exp(np.log(S).mean(1))), arith_mean=to_pop(r, S.mean(1)), median=to_pop(r, np.median(S, 1)))

# ---- phone-fitted combination weights (no case data) ----
X26 = DATA['2026']; zp26, tau26 = X26['zp'], X26['dist']; G = sm.phone_groups(R_, zp26)
def phone_xent(N, a, D, g):
    tot = 0
    for oi, q, _ in G:
        Kk = (1 + tau26[:, oi] / D) ** (-g); w = N[oi] / N[oi].sum(); s = ((N / N.mean())[:, None] ** a * Kk) @ w; s[oi] = 0; s /= s.sum()
        tot -= (q * np.log(s + 1e-12)).sum()
    return tot
best = None
for z0 in [np.zeros(K)] + [np.eye(K)[i] * 3 for i in range(K)]:
    f = lambda th: phone_xent(combo('2026', softmax(th[3:])), th[0], np.exp(th[1]), np.exp(th[2]))
    r_ = minimize(f, np.r_[0.5, np.log(150), np.log(4), z0], method='L-BFGS-B',
                  bounds=[(-1, 3), (np.log(5), np.log(5000)), (np.log(0.3), np.log(8))] + [(-8, 8)] * K)
    if best is None or r_.fun < best.fun: best = r_
W_PHONE = softmax(best.x[3:])
print('phone-fitted combination weights: ' + ', '.join(f'{m} {w:.2f}' for m, w in zip(SRC, W_PHONE)), flush=True)

def fit_map(job):
    r, s, name, N = job; res = MOD[(r, s)].fit(N); return job[:3], res.x, -res.fun

def fit_combo(job):
    r, s = job; M = MOD[(r, s)]; npar = len(M.bounds()); bestc = None
    starts = [np.zeros(K)] + [np.eye(K)[i] * 3 for i in range(K)]
    for z0 in starts:
        p0 = M.fit(combo(r, softmax(z0))).x
        f = lambda th: M.nll(th[:npar], combo(r, softmax(th[npar:])))
        rr = minimize(f, np.r_[p0, z0], method='L-BFGS-B', bounds=M.bounds() + [(-8, 8)] * K)
        if bestc is None or rr.fun < bestc.fun: bestc = rr
    return job, softmax(bestc.x[npar:]), bestc.x[:npar], -bestc.fun

def sim(job):
    r, s, name, N, x = job; hit, cH, cT = MOD[(r, s)].simulate(np.array(x), N, NSIM, H=H, seed=abs(hash(job[:3])) % 2 ** 31)
    return job[:3], hit.mean(0), np.median(cT, 0)

if __name__ == '__main__':
    t0 = time.time(); ctx = mp.get_context('fork')
    with ctx.Pool(WORKERS) as pool:
        CW = {job: (w, x, ll) for job, w, x, ll in pool.imap_unordered(fit_combo, [(r, s) for r in REG for s in STR])}
    print(f'in-sample combinations fitted ({time.time() - t0:.0f}s)', flush=True)
    CAND = {}
    for r in REG:
        other = '2026' if r == '2018' else '2018'
        for s in STR:
            c = dict(CAND0[r]); c['combo_cross'] = combo(r, CW[(other, s)][0]); c['combo_phone'] = combo(r, W_PHONE)
            CAND[(r, s)] = c
    jobs = [(r, s, name, N) for (r, s), c in CAND.items() for name, N in c.items()]
    with ctx.Pool(WORKERS) as pool:
        FIT = {k: (x, ll) for k, x, ll in pool.imap_unordered(fit_map, jobs)}
    for (r, s), (w, x, ll) in CW.items(): FIT[(r, s, 'combo_insample')] = (x, ll); CAND[(r, s)]['combo_insample'] = combo(r, w)
    print(f'all candidates fitted ({time.time() - t0:.0f}s)', flush=True)
    sjobs = [(r, s, name, CAND[(r, s)][name], FIT[(r, s, name)][0]) for (r, s) in CAND for name in CAND[(r, s)]]
    with ctx.Pool(WORKERS) as pool:
        SIM = {k: (p, cT) for k, p, cT in pool.imap_unordered(sim, sjobs)}
    print(f'simulations done ({time.time() - t0:.0f}s)\n', flush=True)

    rng = np.random.default_rng(7); summary = {}
    for r in REG:
        other = '2026' if r == '2018' else '2018'; X = DATA[r]; n = X['n']; daily = X['daily']
        obsT = daily.sum(1); seed = daily[:, :14].sum(1) > 0; hitH = daily[:, :14 + H + 1].sum(1) > 0
        Wb = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(2000)])
        print(f'=============== {r} outbreak ===============')
        for s in STR:
            M = MOD[(r, s)]; c = CAND[(r, s)]
            ZL = {name: M.zone_ll(np.array(FIT[(r, s, name)][0]), N) for name, N in c.items()}
            best1 = max(SRC, key=lambda m: ZL[m].sum()); win_other = max(SRC, key=lambda m: FIT[(other, s, m)][1])
            BS = {name: Wb @ v for name, v in ZL.items()}; Bmax = np.max([BS[m] for m in SRC], 0)
            print(f'  structure {s}: best single map {best1}; the other outbreak\'s best single map ("winner_other") = {win_other}')
            print(f'    {"candidate":<26}{"logL vs best single":>20}{"P(> best single)":>18}{"P(> all singles, resampled)":>29}{"forecast rho":>14}{"Brier":>8}')
            rows = []
            for name in SRC + ['geo_mean', 'arith_mean', 'median', 'combo_insample', 'combo_cross', 'combo_phone']:
                d = ZL[name].sum() - ZL[best1].sum(); p1 = (BS[name] > BS[best1]).mean(); pa = (BS[name] >= Bmax).mean()
                p, cT = SIM[(r, s, name)]; rho = spearmanr(cT, obsT)[0]; m_ = ~seed; brier = np.mean((p[m_] - hitH[m_]) ** 2)
                tag = ' (AIC %+.1f)' % (2 * (K - 1) - 2 * d) if name == 'combo_insample' else (' <- winner_other' if name == win_other else '')
                print(f'    {name:<26}{d:>+20.1f}{p1:>18.2f}{pa:>29.2f}{rho:>14.2f}{brier:>8.3f}{tag}')
                rows.append(dict(candidate=name, dlogL=d, p_beats_best=p1, p_beats_all=pa, rho=rho, brier=brier))
            # forecast averaging across single maps
            Pm = np.mean([SIM[(r, s, m)][0] for m in SRC], 0); Cm = np.mean([SIM[(r, s, m)][1] for m in SRC], 0)
            print(f'    {"forecast average (6 maps)":<26}{"":>20}{"":>18}{"":>29}{spearmanr(Cm, obsT)[0]:>14.2f}{np.mean((Pm[~seed] - hitH[~seed]) ** 2):>8.3f}')
            w = CW[(r, s)][0]; print('    in-sample combination weights: ' + ', '.join(f'{m} {x:.2f}' for m, x in zip(SRC, w)))
            summary[f'{r}_{s}'] = dict(rows=rows, weights_insample=dict(zip(SRC, map(float, w))), best_single=best1, winner_other=win_other)
        print()
    summary['phone_weights'] = dict(zip(SRC, map(float, W_PHONE)))
    json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    print(f'saved data/e7/summary.json ({time.time() - t0:.0f}s)')
