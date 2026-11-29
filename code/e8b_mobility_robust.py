"""E8b: robustness of the e8 invasion test (official map) to dependence between zone-weeks and to model flexibility.
 (1) zone bootstrap with refitting (B=200): resample target zones with replacement, refit gravity and mix (warm starts from the
     full-data fits), LR* = 2 (ll_mix - ll_grav). Reported: share of resamples with no gain, and the mixture weight w.
     [the LR test assumes independent zone-weeks; this does not]
 (2) permutation (B=200): shuffle the phone destination shares among the target zones (same permutation for both cohorts),
     refit the mix; p = P(LR_perm >= LR_obs). Null: the phone shares carry no information beyond gravity (any gain is flexibility).
usage: [WORKERS=8] e8b_mobility_robust.py ROOT -> stdout (data/e8b_mobility_robust.log), data/e8b_mobility_robust.npz
"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import sys, importlib.util, multiprocessing as mp
import numpy as np
from scipy.special import expit
spec = importlib.util.spec_from_file_location('e8', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'e8_mobility_invasion.py'))
e8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e8)
B, WORKERS, Q = int(os.environ.get('B', 200)), int(os.environ.get('WORKERS', 8)), 'official_2019'
S_, N_, FG, FM, PH = {}, {}, {}, {}, {}
for r in ('2026', '2018'):
    S = e8.setup(r); N = S['X']['zp'][Q].values.astype(float); S_[r], N_[r] = S, N
    fg = e8.fit(S, N, 'gravity'); fp = e8.fit(S, N, 'phone'); fm = e8.fit(S, N, 'mix', extra_starts=[np.r_[fg.x, -9], np.r_[fp.x, 9]])
    FG[r], FM[r] = fg, fm; PH[r] = [sh * (~S['coh']) / (sh * (~S['coh'])).sum() for _, sh, _ in S['M'].groups]


def boot(r, b):
    S = S_[r]; rng = np.random.default_rng(1000 + b); idx = np.where(S['tgt'])[0]
    wz = np.bincount(rng.choice(idx, len(idx)), minlength=S['X']['n']).astype(float)
    g = e8.fit(S, N_[r], 'gravity', extra_starts=[FG[r].x], wz=wz, quick=True)
    m = e8.fit(S, N_[r], 'mix', extra_starts=[FM[r].x, np.r_[g.x, -9], np.r_[g.x, 0]], wz=wz, quick=True)
    return r, 'boot', 2 * (g.fun - m.fun), expit(m.x[8])


def perm(r, b):
    S = S_[r]; rng = np.random.default_rng(5000 + b); idx = np.where(S['tgt'])[0]; pi = rng.permutation(idx); ph = []
    for sh in PH[r]: s2 = sh.copy(); s2[idx] = sh[pi]; ph.append(s2 / s2.sum())
    m = e8.fit(S, N_[r], 'mix', extra_starts=[np.r_[FG[r].x, w] for w in (-9, -2, 0, 2)], ph=ph, quick=True)
    return r, 'perm', 2 * (FG[r].fun - m.fun), expit(m.x[8])


def run(job): f, r, b = job; return (boot if f == 'boot' else perm)(r, b)


if __name__ == '__main__':
    jobs = [(f, r, b) for r in S_ for b in range(B) for f in ('boot', 'perm')]
    with mp.get_context('fork').Pool(WORKERS) as pool: out = list(pool.imap_unordered(run, jobs, chunksize=4))
    SAVE = {}
    for r in S_:
        LR0 = 2 * (FG[r].fun - FM[r].fun); w0 = expit(FM[r].x[8])
        bl = np.array([x[2] for x in out if x[:2] == (r, 'boot')]); bw = np.array([x[3] for x in out if x[:2] == (r, 'boot')])
        pl = np.array([x[2] for x in out if x[:2] == (r, 'perm')])
        print(f'{r}: observed LR {LR0:.1f}, w {w0:.2f}')
        print(f'   zone bootstrap (refit, B={B}): LR* median {np.median(bl):.1f}, 5th pct {np.percentile(bl, 5):.1f}; share with LR* < 1: {np.mean(bl < 1):.3f}; '
              f'w 90% [{np.percentile(bw, 5):.2f}, {np.percentile(bw, 95):.2f}]')
        print(f'   permutation of phone shares (B={B}): null LR median {np.median(pl):.1f}, 95th pct {np.percentile(pl, 95):.1f}, max {pl.max():.1f}; '
              f'p = {(1 + np.sum(pl >= LR0)) / (B + 1):.4f}')
        SAVE[r] = dict(LR0=LR0, w0=w0, boot_LR=bl, boot_w=bw, perm_LR=pl)
    np.savez(os.path.join(sys.argv[1], 'data', 'e8b_mobility_robust.npz'), **{f'{r}_{k}': v for r, d in SAVE.items() for k, v in d.items()})
