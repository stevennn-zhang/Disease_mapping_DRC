"""E2: discrete-time stochastic metapopulation SEIR model of Ebola spread between health zones.

Compartments per zone i: S, E (latent; Erlang, k_E stages, mean MU_E days), I (infectious; Erlang, k_I stages, mean MU_I days), R.
Daily new infections in zone i:
    inf_i(d) = beta(t) * S_i(d)/N_i * [ (1-m) I_i(d) + m * sum_j P_ji I_j(d) ] + eps
    P_ji = N_i^a exp(-tau_ij / D) / sum_k N_k^a exp(-tau_kj / D)   (where infectious travellers from j go; gravity model)
Symptom onsets (E -> I) follow infections after the latent period; observed cases = rho x onsets, NegBin(k) noise:
    E[c_i(d)] = rho * sum_s f_E(s) inf_i(d - s)
Fitting: E and I are reconstructed from the observed cases (I_i(d) = sum_u surv_I(u) c_i(d-u) / rho; S_i = N_i - cumulative/rho),
which gives an exact likelihood conditional on the case history; beta(t) per 56-day block, m, a, D, k, eps by maximum likelihood.
R(t) = beta(t) * MU_I. Implied generation interval mean = MU_E + MU_I (1 + 1/k_I) / 2 = 15.3 d with the defaults.
(c) Forward chain-binomial simulation of the fitted SEIR, seeded with the first 14 days of cases: does it reproduce the outbreak?

usage: [REGION=2018|2026] [DIST=road|euclid] [RHO=0.5] [MU_E=9.4] [MU_I=7.9] e2_seir.py ROOT
"""
import os, sys, importlib.util, json
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import gamma as gam

R_ = sys.argv[1]
spec = importlib.util.spec_from_file_location('data_loader', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_loader.py'))
dl = importlib.util.module_from_spec(spec); spec.loader.exec_module(dl)
E = os.environ.get
X = dl.load(R_, region=E('REGION', '2018'), dist=E('DIST', 'road'), zones=E('ZONES'), casedef=E('CASEDEF'))
zp, SRC, dist, daily, days, scored, n = X['zp'], X['SRC'], X['dist'], X['daily'], X['days'], X['scored'], X['n']
RHO, MU_E, MU_I, KE, KI = float(E('RHO', 0.5)), float(E('MU_E', 9.4)), float(E('MU_I', 7.9)), int(E('K_E', 2)), int(E('K_I', 2))
NSIM = int(E('NSIM', 40)); rng = np.random.default_rng(3); offdiag = ~np.eye(n, dtype=bool)
print(f'SEIR metapopulation model | region={X["region"]} zones={n} distance={X["distkind"]} | {daily.shape[1]} days, {daily.sum():.0f} cases')
print(f'latent Erlang(k={KE}, mean {MU_E} d); infectious Erlang(k={KI}, mean {MU_I} d); ascertainment rho={RHO}; '
      f'implied generation interval mean {MU_E + MU_I * (1 + 1 / KI) / 2:.1f} d')

L = 60; s = np.arange(1, L + 1)
fE = gam.cdf(s, KE, scale=MU_E / KE) - gam.cdf(s - 1, KE, scale=MU_E / KE); fE /= fE.sum()          # infection -> onset delay
survI = 1 - gam.cdf(np.arange(L) + 0.5, KI, scale=MU_I / KI)                                          # still infectious u days after onset
y = daily / RHO                                                                                        # true onsets
I = np.zeros_like(y)
for u in range(L): I[:, u:] += survI[u] * y[:, :y.shape[1] - u]
cumy = np.cumsum(y, 1)
T = daily.shape[1]; t0 = 30
blk = np.minimum(np.arange(T) // 56, (T - 1) // 56); NB = blk.max() + 1                             # beta block by infection day
W8 = np.broadcast_to(scored[None, :], daily.shape).astype(float).copy(); W8[:, :t0] = 0

def pops(src):
    return np.full(n, zp[SRC].values.mean()) if src == 'equal' else zp[src].values.astype(float)

def unpack(p):
    return np.exp(p[:NB]), 1 / (1 + np.exp(-p[NB])), p[NB + 1], np.exp(p[NB + 2]), np.exp(p[NB + 3]), np.exp(p[NB + 4])  # R, m, a, D, k, eps

def gravity(N, a, Dd):
    A = ((N / N.mean())[:, None] ** a) * np.exp(-dist / Dd) * offdiag
    return A / A.sum(0, keepdims=True)

def expected(p, N):
    Rt, m, a, Dd, k, eps = unpack(p)
    P = gravity(N, a, Dd); Sfrac = np.clip(1 - cumy / N[:, None], 0, 1)
    inf = (Rt / MU_I)[blk][None, :] * Sfrac * ((1 - m) * I + m * (P @ I)) + eps                     # infections on day d
    mu = np.zeros_like(inf)
    for lag, w in zip(s, fE): mu[:, lag:] += w * inf[:, :T - lag]
    return RHO * mu + 1e-9, k

def nll(p, N):
    mu, k = expected(p, N)
    return -np.sum(W8 * (gammaln(daily + k) - gammaln(k) - gammaln(daily + 1) + k * np.log(k / (k + mu)) + daily * np.log(mu / (k + mu))))

bounds = [(-4, 3)] * NB + [(-9, 3), (-1, 3), (np.log(5), np.log(2000)), (np.log(0.01), np.log(100)), (-15, 0)]
fits = {}
for src in SRC + ['equal']:
    N = pops(src); best = None
    for lm in (-3.0, -1.5, 0.0):
        for dd in (20.0, 60.0):
            r = minimize(nll, np.r_[np.zeros(NB), lm, 0.5, np.log(dd), np.log(0.5), np.log(1e-3)], args=(N,), method='L-BFGS-B', bounds=bounds)
            if best is None or r.fun < best.fun: best = r
    fits[src] = best
top = max(-fits[q].fun for q in SRC)
print('\n(a) fit of each population map (log-likelihood relative to the best map; equal = no population information):')
for q in SRC + ['equal']:
    Rt, m, a, Dd, k, eps = unpack(fits[q].x)
    print(f'  {q:<26} {-fits[q].fun - top:+7.1f}   m={m:.3f} a={a:.2f} D={Dd:.0f} k={k:.2f}  R(t) {np.round(Rt, 2)}')
bestsrc = max(SRC, key=lambda q: -fits[q].fun)
json.dump({q: [-fits[q].fun - top] + list(map(float, fits[q].x)) for q in SRC + ['equal']},
          open(os.path.join(R_, 'data', f'e2_seir_{X["region"]}_{X["distkind"]}_fits.json'), 'w'))

# (b) depletion check: how far below 1 does S/N fall?
N = pops(bestsrc); sf = 1 - cumy[:, -1] / N
print(f'\n(b) susceptible fraction at the end (best map, rho={RHO}): min {sf.min():.4f} in {zp.Nom[int(np.argmin(sf))]}; median among infected zones {np.median(sf[daily.sum(1) > 0]):.4f}')

# (c) forward stochastic simulation (chain-binomial SEIR with Erlang stages), fitted parameters of the best map
Rt, m, a, Dd, k, eps = unpack(fits[bestsrc].x); P = gravity(N, a, Dd); beta = Rt / MU_I
eps = eps * float(E('SIM_EPS', 1.0))                                                                   # SIM_EPS=0: no background importations
pE, pI = KE / MU_E, KI / MU_I                                                                          # daily stage-exit probabilities
obs_zones = daily.sum(1) > 0; first_obs = np.where(obs_zones, np.argmax(daily > 0, 1), -1)
tot, nz_, match, firsts = [], [], [], []
for it in range(NSIM):
    Ec = np.zeros((n, KE), int); Ic = np.zeros((n, KI), int); S = N.round().astype(int).copy(); cases = np.zeros((n, T), int)
    for d in range(T):
        if d < 14:                                                                                     # seed: observed onsets enter I
            new_on = rng.binomial(1, 1.0, n) * np.round(daily[:, d] / RHO).astype(int)
            Ic[:, 0] += new_on; cases[:, d] += daily[:, d].astype(int); S -= new_on
        Itot = Ic.sum(1)
        lam = beta[blk[d]] * (S / N) * ((1 - m) * Itot + m * (P @ Itot)) + eps
        new_inf = np.minimum(rng.negative_binomial(k, k / (k + lam)), S)                               # overdispersed transmission
        S -= new_inf
        outE = rng.binomial(Ec, pE); outI = rng.binomial(Ic, pI)
        Ec -= outE; Ec[:, 1:] += outE[:, :-1]; Ec[:, 0] += new_inf
        onset = outE[:, -1]; Ic -= outI; Ic[:, 1:] += outI[:, :-1]; Ic[:, 0] += onset
        if d >= 14: cases[:, d] += rng.binomial(onset, RHO)
    inf_z = cases.sum(1) > 0
    tot.append(cases.sum()); nz_.append(inf_z.sum()); match.append((inf_z & obs_zones).sum() / max(obs_zones.sum(), 1))
    fz = np.where(inf_z, np.argmax(cases > 0, 1), -1); both = (fz >= 0) & (first_obs >= 0); firsts.append(np.corrcoef(fz[both], first_obs[both])[0, 1] if both.sum() > 3 else np.nan)
q = lambda v: f'median {np.median(v):.0f} (90% {np.percentile(v, 5):.0f}-{np.percentile(v, 95):.0f})'
print(f'\n(c) {NSIM} forward simulations from the fitted SEIR ({bestsrc}), seeded with the first 14 days of cases; background importation x{E("SIM_EPS", "1")}:')
print(f'  total cases: {q(tot)}  vs observed {daily.sum():.0f}')
print(f'  zones with cases: {q(nz_)}  vs observed {obs_zones.sum()}')
print(f'  share of observed infected zones also infected in the simulation: median {np.median(match):.2f}')
print(f'  correlation of first-case day (simulated vs observed, zones infected in both): median {np.nanmedian(firsts):.2f}')
