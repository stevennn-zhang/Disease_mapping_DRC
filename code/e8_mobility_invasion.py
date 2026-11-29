"""E8: does phone mobility predict WHERE Ebola spreads (zone invasions) better than distance gravity?
Motivation: the whole-outbreak likelihood (e4/e6) is dominated by local transmission inside already-infected zones, where
mobility barely matters (S3 vs S0: P(>0) 0.80-0.92). Ebengo et al. (Science 2026) tested mobility on invasions: which zones
report cases. Following them, this script models the invasion events directly.

Pre-specified analysis (fixed before running; all results reported):
 Invasion-hazard model, weekly discrete time. For zone i not yet invaded (no reported case yet), the hazard of its first
 reported case in week w is 1 - exp(-lambda_i(w)), with
   lambda_i(w) = sum_c beta_c * share_ci * F_c(w)          # outflow from the two Flowminder origin cohorts
               + gamma * sum_{j infected, not cohort} G_ji(a, D, g) F_j(w)   # secondary spread, gravity, same in all models
               + eps * (N_i / mean N)^b                  # background
   F = expected newly infected people, lagged by the latent period (cases / rho convolved with the infectious period and the
   latent distribution: the SEIR model's own pressure term).
 share_ci (where cohort c's travellers go):
   gravity : N_i^a K(tau_oi) from the cohort's origins (weighted by origin population), power kernel K = (1 + tau/D)^-g
   phone   : observed Flowminder destination shares (pre-outbreak period)
   mix     : (1 - w) gravity + w phone,  w in [0, 1]
 Tests (Holm-corrected across T1-T3; one-sided):
   T1 (primary)   2026: mix vs gravity likelihood-ratio test (does phone add to gravity?); boundary at w=0 -> p = 0.5 P(chi2_1 > LR)
   T2 (replicate) 2018: the same (2026 phone data used as a proxy; the North Kivu cohort = the 2018 epicentre)
   T3 (SEIR)      2026: invasion part of the full SEIR likelihood (zone-weeks before and at first case), S3 vs S2 (they differ
                  only in phone mobility), e4 fits, zone bootstrap P(S3 <= S2)
 Also reported: mix vs phone (does gravity add to phone?); AUC of each share for 'ever invaded'; every population map.
Targets: all zones outside the two cohorts. Uses the road travel time; population map = each map in turn (official primary).
usage: e8_mobility_invasion.py ROOT -> stdout (data/e8_mobility.log), data/e8_mobility.json
"""
import os, sys, json, importlib.util
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2
from scipy.special import expit, logit

R_ = sys.argv[1]; D_ = os.path.join(R_, 'data')
def load(n):
    s = importlib.util.spec_from_file_location(n, os.path.join(os.path.dirname(os.path.abspath(__file__)), n + '.py'))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
dl, sm = load('data_loader'), load('seir_model')
WK = 7


def setup(r):
    X = dl.load(R_, region=r, dist='road'); M = sm.Model(X, root=R_); M.groups = sm.phone_groups(R_, X['zp'])
    T = X['daily'].shape[1]; nW = T // WK
    # pressure: infectious people lagged by the latent period (expected new infections arising per unit beta)
    Fd = np.zeros_like(M.I)
    for lag, w in zip(M.s, M.fE): Fd[:, lag:] += w * M.I[:, :T - lag]
    F = Fd[:, :nW * WK].reshape(X['n'], nW, WK).sum(2)                     # zone x week
    cw = X['daily'][:, :nW * WK].reshape(X['n'], nW, WK).sum(2)
    first = np.where(cw.sum(1) > 0, (cw > 0).argmax(1), nW)                  # week of first reported case (nW = never)
    coh = np.zeros(X['n'], bool)
    for oi, _, _ in M.groups: coh[oi] = True
    tgt = ~coh & (first > 0)                                                  # targets: outside cohorts, not cases in week 0
    return dict(X=X, M=M, F=F, first=first, coh=coh, tgt=tgt, nW=nW, tau=X['dist'])


def grav_share(S, N, oi, a, D, g):
    K = (1 + S['tau'][:, oi] / D) ** (-g); w = N[oi] / N[oi].sum(); s = ((N / N.mean())[:, None] ** a * K) @ w
    s[S['coh']] = 0; return s / s.sum()


def make_nll(S, N, kind, wz=None, ph=None):
    X, M, F, first, tgt, nW = S['X'], S['M'], S['F'], S['first'], S['tgt'], S['nW']; n = X['n']
    G_ph = [sh * (~S['coh']) / (sh * (~S['coh'])).sum() for _, sh, _ in M.groups] if ph is None else ph
    wz = np.ones(n) if wz is None else wz
    Fc = [F[oi].sum(0) for oi, _, _ in M.groups]                              # cohort pressure per week
    Fo = F * (~S['coh'])[:, None]                                            # other infected zones
    wk = np.arange(nW)[None, :]; risk = (wk <= first[:, None]) & tgt[:, None]; event = (wk == first[:, None]) & tgt[:, None]
    # parameters: log beta_1, log beta_2, log gamma, log eps, b, a, log D, log g, [logit w]
    def lam(p):
        b1, b2, ga, ep = np.exp(p[:4]); b, a, Dk, g = p[4], p[5], np.exp(p[6]), np.exp(p[7])
        K = (1 + S['tau'] / Dk) ** (-g) * M.offdiag; A = (N / N.mean())[:, None] ** a * K; P = A / A.sum(0, keepdims=True)
        L = ga * (P @ Fo) + (ep * (N / N.mean()) ** b)[:, None]
        for c, (bc, (oi, _, _)) in enumerate(zip((b1, b2), M.groups)):
            sg = grav_share(S, N, oi, a, Dk, g)
            if kind == 'gravity': sh = sg
            elif kind == 'phone': sh = G_ph[c]
            else: w = expit(p[8]); sh = (1 - w) * sg + w * G_ph[c]
            L = L + bc * sh[:, None] * Fc[c][None, :]
        return L
    def nll(p):
        L = lam(p) + 1e-12
        return -(wz[:, None] * (np.where(event, np.log1p(-np.exp(-L)), 0) - np.where(risk & ~event, L, 0))).sum()
    return nll, lam


def fit(S, N, kind, extra_starts=(), wz=None, ph=None, quick=False):
    nll, _ = make_nll(S, N, kind, wz, ph); best = None
    bnd = [(-12, 4)] * 4 + [(0, 2), (-1, 3), (np.log(5), np.log(2000)), (np.log(0.3), np.log(8))] + ([(-9, 9)] if kind == 'mix' else [])
    sts = [] if quick else [np.r_[-4, -4, -6, -6, 0.5, 1, np.log(100), np.log(2)], np.r_[-2, -2, -4, -8, 1, 0.5, np.log(30), np.log(1)],
               np.r_[-6, -6, -8, -5, 0.2, 1.5, np.log(300), np.log(4)]]
    for st in sts:
        for w0 in ((-3, 0, 3) if kind == 'mix' else (None,)):
            r = minimize(nll, st if w0 is None else np.r_[st, w0], method='L-BFGS-B', bounds=bnd)
            if best is None or r.fun < best.fun: best = r
    for st in extra_starts:
        r = minimize(nll, st, method='L-BFGS-B', bounds=bnd)
        if best is None or r.fun < best.fun: best = r
    return best


def auc(score, y):
    o = np.argsort(score); rk = np.empty(len(score)); rk[o] = np.arange(1, len(score) + 1)
    n1 = y.sum(); n0 = len(y) - n1; return (rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def seir_invasion_T3(r, maps):
    """invasion slice of the SEIR likelihood: zone-days up to and including the first reported case (weekly not needed: daily)"""
    X = dl.load(R_, region=r, dist='road'); d = X['daily']; first = np.where(d.sum(1) > 0, (d > 0).argmax(1), d.shape[1])
    mask = np.arange(d.shape[1])[None, :] <= first[:, None]
    out = {}
    for s, (k, im, mo) in {'S2': ('power', 'pop', 'gravity'), 'S3': ('power', 'pop', 'phone')}.items():
        M = sm.Model(X, kernel=k, importation=im, mob=mo, root=R_); FIT = json.load(open(os.path.join(D_, 'e4', f'fits_{r}_{s}.json')))
        W8 = M.W8.copy(); M.W8 = W8 * mask
        for q in maps: out[(s, q)] = M.zone_ll(np.array(FIT[q][1:]), X['zp'][q].values.astype(float))
    return out


if __name__ == '__main__':
    rng = np.random.default_rng(11); RES = {}; pv = {}
    for r in ('2026', '2018'):
        S = setup(r); zp = S['X']['zp']; maps = [m for m in S['X']['SRC']]
        y = (S['first'] < S['nW'])[S['tgt']]
        print(f'=============== {r} outbreak: {S["tgt"].sum()} target zones, {y.sum()} invaded; {S["nW"]} weeks ===============')
        print(f'  {"map":<28}{"logL grav":>10}{"phone":>8}{"mix":>8}{"w":>6}{"LR mix-grav":>13}{"p":>9}{"LR mix-phone":>14}{"p":>9}{"AUC grav":>10}{"AUC phone":>10}')
        for q in maps:
            N = zp[q].values.astype(float)
            fg, fp = fit(S, N, 'gravity'), fit(S, N, 'phone')
            fm = fit(S, N, 'mix', extra_starts=[np.r_[fg.x, -9], np.r_[fp.x, 9]])
            lg, lp, lm = -fg.fun, -fp.fun, -fm.fun; w = expit(fm.x[8])
            LRg, LRp = max(2 * (lm - lg), 0), max(2 * (lm - lp), 0)
            p_g, p_p = 0.5 * chi2.sf(LRg, 1), 0.5 * chi2.sf(LRp, 1)
            # AUC of cohort outflow share (sum over the two cohorts, each normalised) for 'ever invaded'
            a, Dk, g = fg.x[5], np.exp(fg.x[6]), np.exp(fg.x[7])
            sg = sum(grav_share(S, N, oi, a, Dk, g) for oi, _, _ in S['M'].groups)
            sp = sum(sh * (~S['coh']) for _, sh, _ in S['M'].groups)
            ag, ap = auc(sg[S['tgt']], y), auc(sp[S['tgt']], y)
            print(f'  {q:<28}{lg:>10.1f}{lp - lg:>+8.1f}{lm - lg:>+8.1f}{w:>6.2f}{LRg:>13.1f}{p_g:>9.1e}{LRp:>14.1f}{p_p:>9.1e}{ag:>10.2f}{ap:>10.2f}')
            RES[f'{r}_{q}'] = dict(ll_grav=lg, ll_phone=lp, ll_mix=lm, w=w, LR_mix_grav=LRg, p_phone_adds=p_g, LR_mix_phone=LRp,
                                  p_grav_adds=p_p, auc_grav=ag, auc_phone=ap)
            if q == 'official_2019': pv['T1' if r == '2026' else 'T2'] = p_g
        # T3
        Z = seir_invasion_T3(r, maps); n = S['X']['n']; Wb = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(4000)])
        print(f'  T3 SEIR invasion slice (zone-days up to first case), S3 - S2 (e4 fits), zone bootstrap:')
        for q in maps:
            dz = Z[('S3', q)] - Z[('S2', q)]; bs = Wb @ dz; p3 = (bs <= 0).mean()
            print(f'    {q:<28}{dz.sum():>+8.1f}  90% [{np.percentile(bs, 5):+.1f}, {np.percentile(bs, 95):+.1f}]  P(<=0) {p3:.3f}')
            RES[f'{r}_{q}']['T3_gain'] = float(dz.sum()); RES[f'{r}_{q}']['T3_p'] = float(p3)
            if q == 'official_2019' and r == '2026': pv['T3'] = p3
        print()
    # Holm across T1-T3 (official map)
    order = sorted(pv, key=pv.get); m = len(order); adj = {}; run = 0
    for i, t in enumerate(order): run = max(run, min(1, (m - i) * pv[t])); adj[t] = run
    print('Pre-specified tests (official map), one-sided p, Holm-adjusted:')
    for t in ('T1', 'T2', 'T3'): print(f'  {t}: p = {pv[t]:.2e}   Holm {adj[t]:.2e}')
    RES['tests'] = dict(raw=pv, holm=adj)
    json.dump(RES, open(os.path.join(D_, 'e8_mobility.json'), 'w'), indent=1, default=float)
