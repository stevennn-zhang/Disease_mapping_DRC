"""E8c: sensitivity of the invasion test (e8, official map) to the Flowminder 'No data' zones, which e8 reads as phone share 0.
Those zones are removed from the invasion targets; everything else is as in e8 (gravity, phone and mixture fits, LR tests).
usage: e8c_nodata_sensitivity.py ROOT -> stdout (data/e8c_nodata_sensitivity.log)
"""
import os, sys, importlib.util
import numpy as np, pandas as pd
from scipy.stats import chi2
from scipy.special import expit

here = os.path.dirname(os.path.abspath(__file__)); R_ = sys.argv[1]; D_ = os.path.join(R_, 'data')
spec = importlib.util.spec_from_file_location('e8', os.path.join(here, 'e8_mobility_invasion.py'))
e8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e8)
fm = pd.read_csv(os.path.join(D_, 'extra', 'fm_ituri_subscriber_days.csv'))
nd_k = {(e8.sm.norm(pv), e8.sm.norm(z)) for pv, z, f in zip(fm.Province, fm['Health Zone'], fm.Flag) if f == 'No data'}
print('Sensitivity: Flowminder "No data" zones (read as share 0 in e8) excluded from the targets; official map')
for r in ('2026', '2018'):
    S = e8.setup(r); zp = S['X']['zp']
    nd = np.array([(e8.sm.norm(pv), e8.sm.FM_ALIAS.get(e8.sm.norm(z), e8.sm.norm(z))) in nd_k for pv, z in zip(zp.PROVINCE, zp.Nom)])
    S['tgt'] = S['tgt'] & ~nd; N = zp['official_2019'].values.astype(float)
    fg, fp = e8.fit(S, N, 'gravity'), e8.fit(S, N, 'phone')
    fm_ = e8.fit(S, N, 'mix', extra_starts=[np.r_[fg.x, -9], np.r_[fp.x, 9]])
    lg, lp, lm = -fg.fun, -fp.fun, -fm_.fun
    LRg, LRp = max(2 * (lm - lg), 0), max(2 * (lm - lp), 0)
    print(f'  {r}: {S["tgt"].sum()} targets; phone-gravity {lp - lg:+.1f}; mix-gravity LR {LRg:.1f} p {0.5 * chi2.sf(LRg, 1):.1e}; '
          f'w {expit(fm_.x[8]):.2f}; mix-phone LR {LRp:.1f} p {0.5 * chi2.sf(LRp, 1):.1e}')
