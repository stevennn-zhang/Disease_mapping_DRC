"""E9c: forward simulations for S4 (gravity-phone mixture, e9 fits), same protocol as e4 (300 simulations from the first 14 days,
fitted population-weighted importations kept), written in e4's zone-file format so figures treat S4 like S0-S3.
usage: [WORKERS=10] [NSIM=300] e9c_sim_S4.py ROOT -> data/e4/zones_{2018,2026}_S4.csv
"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import sys, json, importlib.util, multiprocessing as mp
import numpy as np, pandas as pd
R_ = sys.argv[1]; D_ = os.path.join(R_, 'data'); WORKERS, NSIM, H = int(os.environ.get('WORKERS', 10)), int(os.environ.get('NSIM', 300)), 120
def load(n):
    s = importlib.util.spec_from_file_location(n, os.path.join(os.path.dirname(os.path.abspath(__file__)), n + '.py'))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
dl, sm = load('data_loader'), load('seir_model')
DATA = {r: dl.load(R_, region=r, dist='road') for r in ('2018', '2026')}
MOD = {r: sm.Model(DATA[r], kernel='power', importation='pop', mob='mix', root=R_) for r in DATA}
FIT = {r: json.load(open(os.path.join(D_, 'e4', f'fits_{r}_S4.json'))) for r in DATA}

def job(j):
    r, q = j; x = np.array(FIT[r][q][1:]); N = DATA[r]['zp'][q].values.astype(float)
    hit, cH, cT = MOD[r].simulate(x, N, NSIM, H=H, seed=abs(hash((r, 'S4', q))) % 2 ** 31)
    return j, hit.mean(0), np.median(cH, 0), np.median(cT, 0), MOD[r].zone_ll(x, N)

if __name__ == '__main__':
    with mp.get_context('fork').Pool(WORKERS) as pool:
        SIM = {j: v for j, *v in pool.imap_unordered(job, [(r, q) for r in DATA for q in FIT[r]])}
    for r in DATA:
        Z = pd.read_csv(os.path.join(D_, 'e4', f'zones_{r}_S3.csv'))[['Nom', 'ZSCode', 'obsT', 'obsH', 'seeded', 'lon']]
        for q in FIT[r]:
            p, cH, cT, ll = SIM[(r, q)]; Z[f'p_{q}'], Z[f'cH_{q}'], Z[f'cT_{q}'], Z[f'll_{q}'] = p, cH, cT, ll
        Z.to_csv(os.path.join(D_, 'e4', f'zones_{r}_S4.csv'), index=False); print(f'saved data/e4/zones_{r}_S4.csv')
