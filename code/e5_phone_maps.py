"""E5: an outbreak-independent test of the population maps with phone mobility (Flowminder, Vodacom CDRs, 2026 cohorts).
Observed: share of presence days of each cohort (Ituri: Bunia, Rwampara, Mongbwalu, Nyankunde; North Kivu: Katwa, Beni,
Butembo) spent in each other health zone of the 2026 study region (pre-outbreak 'prior' period), q_i.
Predicted by a gravity model with a given population map: p_i proportional to sum_{j in cohort} w_j N_i^a K(tau_ij), over zones
outside the cohort; w_j = population share of origin j (same map); K = exp(-tau/D) or (1 + tau/D)^-g (road travel time).
(a) fit (a, D[, g]) per map by minimum cross-entropy -sum q log p, both cohorts jointly; report KL(q || p) and the rank
    correlation of p and q over zones with q > 0, per cohort.
(b) the gravity parameters fitted to the outbreak (e4 S0 / S1) instead of fitted to phone data: does the outbreak-fitted
    mobility predict phone mobility?
usage: e5_phone_maps.py ROOT -> stdout (data/e5_phone_maps.log)
"""
import os, sys, json, importlib.util
import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

R_ = sys.argv[1]
def load(n):
    s = importlib.util.spec_from_file_location(n, os.path.join(os.path.dirname(os.path.abspath(__file__)), n + '.py'))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
dl, sm = load('data_loader'), load('seir_model')
X = dl.load(R_, region='2026', dist='road'); zp, tau, n = X['zp'], X['dist'], X['n']
SRC = X['SRC']; G = sm.phone_groups(R_, zp)
print(f'2026 study region: {n} zones; maps {SRC}')
for oi, q, name in G: print(f'  {name}: origins {list(zp.Nom.values[oi])}; {int((q > 0).sum())} destination zones with presence; top: '
                           + ', '.join(f'{zp.Nom[i]} {q[i]:.1%}' for i in np.argsort(-q)[:4]))

def pred(N, a, D, g, kernel):
    out = []
    for oi, q, _ in G:
        K = np.exp(-tau[:, oi] / D) if kernel == 'exp' else (1 + tau[:, oi] / D) ** (-g)
        w = N[oi] / N[oi].sum(); s = ((N / N.mean())[:, None] ** a * K) @ w; s[oi] = 0; out.append(s / s.sum())
    return out

def xent(P): return -sum((q * np.log(p + 1e-12)).sum() for (oi, q, _), p in zip(G, P))
def kl(P): return [float((q[q > 0] * np.log(q[q > 0] / (p[q > 0] + 1e-12))).sum()) for (oi, q, _), p in zip(G, P)]
def rho(P): return [spearmanr(q[q > 0], p[q > 0])[0] for (oi, q, _), p in zip(G, P)]

res = {}
for kernel in ('exp', 'power'):
    print(f'\n(a) gravity model fitted to phone mobility, kernel={kernel}: KL divergence (lower = closer; per cohort Ituri / North Kivu) '
          f'and rank correlation of predicted vs observed destination shares')
    for src in SRC + ['equal']:
        N = np.full(n, zp[SRC].values.mean()) if src == 'equal' else zp[src].values.astype(float)
        f = lambda th: xent(pred(N, th[0], np.exp(th[1]), np.exp(th[2]) if kernel == 'power' else 1, kernel))
        best = None
        for a0 in (0.3, 1.0):
            for d0 in (np.log(60), np.log(300)):
                r = minimize(f, [a0, d0, np.log(2)], method='L-BFGS-B', bounds=[(-1, 3), (np.log(5), np.log(5000)), (np.log(0.3), np.log(8))])
                if best is None or r.fun < best.fun: best = r
        a, D, g = best.x[0], np.exp(best.x[1]), np.exp(best.x[2]); P = pred(N, a, D, g, kernel); res[(kernel, src)] = best.fun
        print(f'  {src:<26} KL {kl(P)[0]:.3f} / {kl(P)[1]:.3f}   rank corr {rho(P)[0]:.2f} / {rho(P)[1]:.2f}   a={a:.2f} D={D:.0f}' + (f' g={g:.2f}' if kernel == 'power' else ''))
    b = min(SRC, key=lambda s: res[(kernel, s)])
    print('  cross-entropy relative to the best map (x1000; lower = better): ' + ', '.join(f'{s} {1000 * (res[(kernel, s)] - res[(kernel, b)]):+.0f}' for s in SRC + ['equal']))

for s, kernel in (('S0', 'exp'), ('S1', 'power')):
    fp = os.path.join(R_, 'data', 'e4', f'fits_2026_{s}.json')
    if not os.path.exists(fp): print(f'\n(b) {fp} not found yet'); continue
    fits = json.load(open(fp)); M = sm.Model(X, kernel=kernel); print(f'\n(b) gravity parameters fitted to the 2026 OUTBREAK ({s}, kernel={kernel}) applied to phone mobility:')
    for src in SRC + ['equal']:
        N = np.full(n, zp[SRC].values.mean()) if src == 'equal' else zp[src].values.astype(float)
        pr = M.unpack(np.array(fits[src][1:])); P = pred(N, pr['a'], pr['D'], pr.get('g', 1), kernel)
        print(f'  {src:<26} KL {kl(P)[0]:.3f} / {kl(P)[1]:.3f}   rank corr {rho(P)[0]:.2f} / {rho(P)[1]:.2f}   (outbreak fit: a={pr["a"]:.2f} D={pr["D"]:.0f})')
