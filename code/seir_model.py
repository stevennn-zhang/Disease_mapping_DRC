"""Discrete-time stochastic metapopulation SEIR model (shared by e4_structures.py; same model as e2_seir.py / e3 with the default
structure), with switchable structure:
  kernel     'exp'     K_ij = exp(-tau_ij / D)                  (e2 default)
             'power'   K_ij = (1 + tau_ij / D)^(-g)             heavy tail: occasional long-distance spread (Meyer & Held 2014)
  importation 'uniform' eps                                     (e2 default)
             'pop'     eps_i = eps (N_i / mean N)^b             background importations scale with zone size (big cities)
  mob        'gravity' P_ji = N_i^a K_ij / sum_k N_k^a K_kj       (e2 default)
             'phone'   for the two Flowminder origin cohorts (Ituri: Bunia, Rwampara, Mongbwalu, Nyankunde; North Kivu: Katwa,
                       Beni, Butembo), the share of travel leaving the cohort's zones goes to destinations in proportion to the
                       observed presence days (pre-outbreak 'prior' period; Vodacom CDRs, 2026); travel among the cohort's own
                       zones keeps the gravity split. Other origins keep the gravity model.
             'mix'     as 'phone', but the cohorts' columns are (1 - w) gravity + w phone, w fitted (e8: phone adds to gravity)
Daily infections inf_i(d) = beta(t) S_i/N_i [(1-m) I_i + m sum_j P_ij I_j] + eps_i; reported cases = rho x onsets, NegBin(k).
Likelihood conditional on E, I reconstructed from cases (exact given the case history); R(t) = beta MU_I per 56-day block.
"""
import os, unicodedata
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import gamma as gam

norm = lambda s: unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower().replace('-', '').replace(' ', '').replace("'", '')
FM_ALIAS = {'bogosenubia': 'bogosenubea', 'makisokisangani': 'makisokisangan', 'nyakunde': 'nyankunde', 'mongbalu': 'mongbwalu',
            'gethy': 'gety', 'hautsplateaux': 'hautplateau'}


def phone_groups(root, zp, period='Avg days (prior)'):
    """[(origin indices, destination share vector over zp zones (0 at origins / missing), name)] for the two cohorts"""
    out = []
    keys = [(norm(pv), FM_ALIAS.get(norm(x), norm(x))) for pv, x in zip(zp.PROVINCE, zp.Nom)]   # names repeat across provinces
    for f, name in (('fm_ituri_subscriber_days.csv', 'Ituri cohort'), ('fm_nk_subscriber_days.csv', 'North Kivu cohort')):
        d = pd.read_csv(os.path.join(root, 'data', 'extra', f)); d['k'] = list(zip(d.Province.map(norm), d['Health Zone'].map(norm)))
        org = set(d.k[d.Flag == 'Origin']); oi = np.array([i for i, k in enumerate(keys) if k in org])
        v = d.set_index('k')[period].reindex(keys).fillna(0).values.astype(float); v[oi] = 0
        if len(oi) and v.sum() > 0: out.append((oi, v / v.sum(), name))
    return out


class Model:
    def __init__(self, X, kernel='exp', importation='uniform', mob='gravity', root=None, RHO=0.5, MU_E=9.4, MU_I=7.9, KE=2, KI=2, t0=30):
        self.zp, self.dist, self.daily, self.n = X['zp'], X['dist'], X['daily'], X['n']
        self.kernel, self.importation, self.mob = kernel, importation, mob
        self.RHO, self.MU_E, self.MU_I, self.KE, self.KI = RHO, MU_E, MU_I, KE, KI
        self.groups = phone_groups(root, self.zp) if mob in ('phone', 'mix') else []
        L = 60; self.s = np.arange(1, L + 1)
        fE = gam.cdf(self.s, KE, scale=MU_E / KE) - gam.cdf(self.s - 1, KE, scale=MU_E / KE); self.fE = fE / fE.sum()
        survI = 1 - gam.cdf(np.arange(L) + 0.5, KI, scale=MU_I / KI)
        y = self.daily / RHO; I = np.zeros_like(y)
        for u in range(L): I[:, u:] += survI[u] * y[:, :y.shape[1] - u]
        self.I, self.cumy = I, np.cumsum(y, 1); self.T = T = self.daily.shape[1]
        self.blk = np.minimum(np.arange(T) // 56, (T - 1) // 56); self.NB = self.blk.max() + 1
        W8 = np.broadcast_to(X['scored'][None, :], self.daily.shape).astype(float).copy(); W8[:, :t0] = 0; self.W8 = W8
        self.offdiag = ~np.eye(self.n, dtype=bool)
        self.npar = self.NB + 5 + (kernel == 'power') + (importation == 'pop') + (mob == 'mix')

    # parameters: [log R per block], logit m, a, log D, log k, log eps, (log g), (b)
    def unpack(self, p):
        NB = self.NB; j = NB + 5
        q = dict(Rt=np.exp(p[:NB]), m=1 / (1 + np.exp(-p[NB])), a=p[NB + 1], D=np.exp(p[NB + 2]), k=np.exp(p[NB + 3]), eps=np.exp(p[NB + 4]))
        if self.kernel == 'power': q['g'] = np.exp(p[j]); j += 1
        if self.importation == 'pop': q['b'] = p[j]; j += 1
        if self.mob == 'mix': q['w'] = 1 / (1 + np.exp(-p[j]))
        return q

    def bounds(self):
        b = [(-4, 3)] * self.NB + [(-9, 3), (-1, 3), (np.log(5), np.log(2000)), (np.log(0.01), np.log(100)), (-15, 0)]
        if self.kernel == 'power': b.append((np.log(0.3), np.log(8)))
        if self.importation == 'pop': b.append((0.0, 2.0))
        if self.mob == 'mix': b.append((-6.0, 6.0))
        return b

    def starts(self):
        for lm in (-3.0, -1.5, 0.0):
            for dd in (20.0, 60.0):
                p = [np.zeros(self.NB), [lm, 0.5, np.log(dd), np.log(0.5), np.log(1e-3)]]
                if self.kernel == 'power': p.append([np.log(2.0)])
                if self.importation == 'pop': p.append([0.5])
                if self.mob == 'mix': p.append([0.0])
                yield np.concatenate(p)

    def gravity(self, N, q):
        K = np.exp(-self.dist / q['D']) if self.kernel == 'exp' else (1 + self.dist / q['D']) ** (-q['g'])
        A = ((N / N.mean())[:, None] ** q['a']) * K * self.offdiag; P = A / A.sum(0, keepdims=True)
        for oi, share, _ in self.groups:                             # observed destinations for travel leaving the cohort's zones
            inside = np.isin(np.arange(self.n), oi)
            for j in oi:
                stay = P[inside, j].sum(); col = np.where(inside, P[:, j], 0.0); ph = col + (1 - stay) * share
                P[:, j] = ph if self.mob == 'phone' else (1 - q['w']) * P[:, j] + q['w'] * ph
        return P

    def eps_vec(self, N, q):
        return q['eps'] * ((N / N.mean()) ** q['b'] if self.importation == 'pop' else np.ones(self.n))

    def expected(self, p, N):
        q = self.unpack(p); P = self.gravity(N, q); Sfrac = np.clip(1 - self.cumy / N[:, None], 0, 1)
        inf = (q['Rt'] / self.MU_I)[self.blk][None, :] * Sfrac * ((1 - q['m']) * self.I + q['m'] * (P @ self.I)) + self.eps_vec(N, q)[:, None]
        mu = np.zeros_like(inf); T = self.T
        for lag, w in zip(self.s, self.fE): mu[:, lag:] += w * inf[:, :T - lag]
        return self.RHO * mu + 1e-9, q['k']

    def zone_ll(self, p, N):
        mu, k = self.expected(p, N); y = self.daily
        return (self.W8 * (gammaln(y + k) - gammaln(k) - gammaln(y + 1) + k * np.log(k / (k + mu)) + y * np.log(mu / (k + mu)))).sum(1)

    def nll(self, p, N): return -self.zone_ll(p, N).sum()

    def fit(self, N):
        best = None
        for st in self.starts():
            r = minimize(self.nll, st, args=(N,), method='L-BFGS-B', bounds=self.bounds())
            if best is None or r.fun < best.fun: best = r
        return best

    def simulate(self, p, N, nsim, H=120, seed=0, eps_scale=0.0):
        """chain-binomial forward simulation seeded with the first 14 days of observed cases; eps_scale=0: importations off
        unless importation='pop' (then the fitted population-weighted importations are kept, as part of the structure)"""
        rng = np.random.default_rng(seed); q = self.unpack(p); P = self.gravity(N, q); beta = q['Rt'] / self.MU_I
        n, T, KE, KI = self.n, self.T, self.KE, self.KI; pE, pI = KE / self.MU_E, KI / self.MU_I
        eps = self.eps_vec(N, q) * (1.0 if self.importation == 'pop' else eps_scale)
        hit = np.zeros((nsim, n), bool); cumH = np.zeros((nsim, n)); cumT = np.zeros((nsim, n))
        for it in range(nsim):
            Ec = np.zeros((n, KE), int); Ic = np.zeros((n, KI), int); S = N.round().astype(int).copy(); cum = np.zeros(n)
            for d in range(T):
                if d == 14 + H + 1: cumH[it] = cum
                if d < 14:
                    new_on = np.round(self.daily[:, d] / self.RHO).astype(int); Ic[:, 0] += new_on; S -= new_on; cum += self.daily[:, d]
                Itot = Ic.sum(1); lam = beta[self.blk[d]] * (S / N) * ((1 - q['m']) * Itot + q['m'] * (P @ Itot)) + eps
                new_inf = np.minimum(rng.negative_binomial(q['k'], q['k'] / (q['k'] + lam + 1e-12)), np.maximum(S, 0)); S -= new_inf
                outE = rng.binomial(Ec, pE); outI = rng.binomial(Ic, pI)
                Ec -= outE; Ec[:, 1:] += outE[:, :-1]; Ec[:, 0] += new_inf
                onset = outE[:, -1]; Ic -= outI; Ic[:, 1:] += outI[:, :-1]; Ic[:, 0] += onset
                if d >= 14:
                    c = rng.binomial(onset, self.RHO); cum += c
                    if d <= 14 + H: hit[it] |= c > 0
            cumT[it] = cum
            if T <= 14 + H + 1: cumH[it] = cum
        hit |= (self.daily[:, :14].sum(1) > 0)[None, :]
        return hit, cumH, cumT
