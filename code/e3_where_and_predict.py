"""E3: where do population maps matter, and how do they change predictions? (uses the SEIR fits of e2_seir.py)
(a) Per-zone log-likelihood of each map's fitted SEIR model (same likelihood as e2, split by zone); difference vs the best map.
    Check: zone contributions add up to e2's totals.
(b) Forecast from the outbreak's first 14 days: chain-binomial SEIR simulations (as e2 (c)) with each map's own fitted parameters,
    no background importations (spread only by travel between zones), run to the end of the outbreak. Per zone: probability of >= 1 reported case
    by day 14+H, median day of first case; spread across maps.
(c) Severity: simulated reported cases per zone (median, 10-90%) by day 14+H and over the whole outbreak vs observed.
Maps: those in data/e2_seir_{region}_road_fits.json (re-run e2 after adding maps to include them).
usage: [REGION=2018|2026] [H=120] [NSIM=300] e3_where_and_predict.py ROOT -> data/e3_{region}.csv
"""
import os, sys, json, importlib.util
import numpy as np, pandas as pd
from scipy.special import gammaln
from scipy.stats import gamma as gam

R_ = sys.argv[1]; E = os.environ.get
spec = importlib.util.spec_from_file_location('data_loader', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_loader.py'))
dl = importlib.util.module_from_spec(spec); spec.loader.exec_module(dl)
X = dl.load(R_, region=E('REGION', '2018'), dist='road'); REG = X['region']
zp, dist, daily, scored, n = X['zp'], X['dist'], X['daily'], X['scored'], X['n']
fits = json.load(open(os.path.join(R_, 'data', f'e2_seir_{REG}_road_fits.json')))
MAPS = [k for k in fits if k != 'equal']
RHO, MU_E, MU_I, KE, KI = 0.5, 9.4, 7.9, 2, 2                                                 # e2 defaults
H, NSIM = int(E('H', 120)), int(E('NSIM', 300)); rng = np.random.default_rng(5); offdiag = ~np.eye(n, dtype=bool)

# ---- e2 model (identical definitions) ----
L = 60; s = np.arange(1, L + 1)
fE = gam.cdf(s, KE, scale=MU_E / KE) - gam.cdf(s - 1, KE, scale=MU_E / KE); fE /= fE.sum()
survI = 1 - gam.cdf(np.arange(L) + 0.5, KI, scale=MU_I / KI)
y = daily / RHO; I = np.zeros_like(y)
for u in range(L): I[:, u:] += survI[u] * y[:, :y.shape[1] - u]
cumy = np.cumsum(y, 1); T = daily.shape[1]; t0 = 30
blk = np.minimum(np.arange(T) // 56, (T - 1) // 56); NB = blk.max() + 1
W8 = np.broadcast_to(scored[None, :], daily.shape).astype(float).copy(); W8[:, :t0] = 0

def pops(src): return np.full(n, zp[MAPS].values.mean()) if src == 'equal' else zp[src].values.astype(float)
def unpack(p): return np.exp(p[:NB]), 1 / (1 + np.exp(-p[NB])), p[NB + 1], np.exp(p[NB + 2]), np.exp(p[NB + 3]), np.exp(p[NB + 4])
def gravity(N, a, Dd):
    A = ((N / N.mean())[:, None] ** a) * np.exp(-dist / Dd) * offdiag; return A / A.sum(0, keepdims=True)
def zone_ll(p, N):
    Rt, m, a, Dd, k, eps = unpack(p); P = gravity(N, a, Dd); Sfrac = np.clip(1 - cumy / N[:, None], 0, 1)
    inf = (Rt / MU_I)[blk][None, :] * Sfrac * ((1 - m) * I + m * (P @ I)) + eps
    mu = np.zeros_like(inf)
    for lag, w in zip(s, fE): mu[:, lag:] += w * inf[:, :T - lag]
    mu = RHO * mu + 1e-9
    ll = W8 * (gammaln(daily + k) - gammaln(k) - gammaln(daily + 1) + k * np.log(k / (k + mu)) + daily * np.log(mu / (k + mu)))
    return ll.sum(1)

out = zp[['Nom', 'ZSCode']].copy(); out['cases'] = daily.sum(1)
seed = daily[:, :14].sum(1) > 0; out['seeded'] = seed
fd = np.where(daily.sum(1) > 0, np.argmax(daily > 0, 1), -1); out['obs_first_day'] = fd
out['obs_hit_by_H'] = (fd >= 0) & (fd <= 14 + H)
print(f'region {REG}: {n} zones, {int(daily.sum())} cases; maps {MAPS}; {seed.sum()} zones with cases in the first 14 days; '
      f'{int((out.obs_hit_by_H & ~seed).sum())} more zones had cases by day {14 + H}')

# (a) per-zone log-likelihood
LL = {q: zone_ll(np.array(fits[q][1:]), pops(q)) for q in MAPS + ['equal']}
top = max(LL[q].sum() for q in MAPS); best = max(MAPS, key=lambda q: LL[q].sum())
print('\n(a) total log-likelihood relative to best, recomputed by summing zones (e2 value in brackets):')
for q in MAPS + ['equal']:
    out[f'll_{q}'] = LL[q]; d = LL[q] - LL[best]
    o = np.argsort(d); share5 = np.abs(d[o[:5]]).sum() / max(np.abs(d).sum(), 1e-9)
    print(f'  {q:<26} {LL[q].sum() - top:+7.1f} ({fits[q][0]:+.1f})' + ('' if q == best else
          f'   zones worse than {best}: {(d < -0.5).sum()}, better: {(d > 0.5).sum()}; 5 largest |differences| = {share5:.0%} of total; '
          f'most against: {", ".join(f"{zp.Nom[i]} {d[i]:+.1f}" for i in o[:3])}; most for: {", ".join(f"{zp.Nom[i]} {d[i]:+.1f}" for i in o[::-1][:2])}'))

# (b) forecasts from the first 14 days
pE, pI = KE / MU_E, KI / MU_I
for q in MAPS:
    Rt, m, a, Dd, k, eps = unpack(np.array(fits[q][1:])); N = pops(q); P = gravity(N, a, Dd); beta = Rt / MU_I
    hit = np.zeros(n); first = np.full((NSIM, n), np.nan); tot = []; cumH = np.zeros((NSIM, n)); cumT = np.zeros((NSIM, n))
    for it in range(NSIM):
        Ec = np.zeros((n, KE), int); Ic = np.zeros((n, KI), int); S = N.round().astype(int).copy(); fc = np.full(n, -1)
        cum = np.zeros(n)                                                                     # reported cases incl. the observed seed
        for d in range(T):                                                                    # run to the end of the outbreak
            if d == 14 + H + 1: cumH[it] = cum
            if d < 14:
                new_on = np.round(daily[:, d] / RHO).astype(int); Ic[:, 0] += new_on; S -= new_on; cum += daily[:, d]
            Itot = Ic.sum(1); lam = beta[blk[d]] * (S / N) * ((1 - m) * Itot + m * (P @ Itot))
            new_inf = np.minimum(rng.negative_binomial(k, k / (k + lam + 1e-12)), S); S -= new_inf
            outE = rng.binomial(Ec, pE); outI = rng.binomial(Ic, pI)
            Ec -= outE; Ec[:, 1:] += outE[:, :-1]; Ec[:, 0] += new_inf
            onset = outE[:, -1]; Ic -= outI; Ic[:, 1:] += outI[:, :-1]; Ic[:, 0] += onset
            if d >= 14:
                c = rng.binomial(onset, RHO); cum += c
                if d <= 14 + H: fc[(fc < 0) & (c > 0)] = d
        cumT[it] = cum
        if T <= 14 + H + 1: cumH[it] = cum
        hit += (fc >= 0) | seed; first[it, fc >= 0] = fc[fc >= 0]; tot.append(((fc >= 0) | seed).sum())
    for lab, A in (('H', cumH), ('T', cumT)):
        out[f'c{lab}_{q}'] = np.median(A, 0); out[f'c{lab}lo_{q}'] = np.percentile(A, 10, 0); out[f'c{lab}hi_{q}'] = np.percentile(A, 90, 0)
    out[f'totT_{q}'] = np.median(cumT.sum(1))
    out[f'p_{q}'] = hit / NSIM; out[f't_{q}'] = np.nanmedian(np.where(np.isnan(first), np.inf, first), 0)
    out.loc[~np.isfinite(out[f't_{q}']), f't_{q}'] = np.nan
P_ = out[[f'p_{q}' for q in MAPS]].values; new = ~seed
out['p_range'] = P_.max(1) - P_.min(1)
print(f'\n(b) forecast from the first 14 days, horizon {H} days, {NSIM} simulations per map, no background importations:')
for q in MAPS:
    p = out[f'p_{q}'].values
    print(f'  {q:<26} expected zones with cases {p.sum():5.1f} (observed {int(out.obs_hit_by_H.sum())}); '
          f'mean P for zones actually hit later {p[new & out.obs_hit_by_H].mean():.2f}, not hit {p[new & ~out.obs_hit_by_H].mean():.2f}')
print(f'  zones (not seeded) where the probability differs by > 0.2 between maps: {(out.p_range[new] > 0.2).sum()} of {new.sum()}; '
      f'largest: {", ".join(f"{a} {b:.2f}" for a, b in out[new].nlargest(5, "p_range")[["Nom", "p_range"]].values)}')
out['obsH'] = daily[:, :min(14 + H + 1, T)].sum(1); out['obsT'] = daily.sum(1)
from scipy.stats import spearmanr
print(f'\n(c) severity: reported cases per zone, simulated (median of {NSIM}) vs observed; rank correlation over all zones, '
      f'median |log((pred+1)/(obs+1))| over zones with observed or predicted cases:')
for q in MAPS:
    row = []
    for lab in ('H', 'T'):
        p, o = out[f'c{lab}_{q}'].values, out[f'obs{lab}'].values; m_ = (p >= 1) | (o >= 1)
        row.append(f'{"day " + str(14 + H) if lab == "H" else "whole outbreak"}: rho {spearmanr(p, o)[0]:.2f}, '
                   f'error x{np.exp(np.median(np.abs(np.log((p[m_] + 1) / (o[m_] + 1))))):.1f}, total {p.sum():.0f} vs {o.sum():.0f}')
    print(f'  {q:<26} ' + ' | '.join(row))
out.to_csv(os.path.join(R_, 'data', f'e3_{REG}.csv'), index=False)
