"""Table 2: outbreak-independent phone test of the population maps.
Gravity model (destination share ~ N_j^a K(tau_oj), weighted over each cohort's origin zones) fitted to the Flowminder destination
shares of the two 2026 origin cohorts, separately for each map; scored by cross-entropy (x1000, relative to the official map; lower =
closer to observed travel). Point estimates and fitted parameters: e5 (part a). Intervals and P(best): e6 part (c), destination
zones resampled (B=200), gravity refitted per map.
usage: tableS_phone_test.py ROOT -> tables/tableS1_phone_test.md, tables/tableS1_phone_test.csv
"""
import os, sys, re, json
import pandas as pd

R = sys.argv[1]; D = os.path.join(R, 'data'); T = os.path.join(R, 'tables'); os.makedirs(T, exist_ok=True)
NAME = {'official_2019': 'Official (Ministry of Health)', 'worldpop_1km_2019': 'WorldPop 1 km', 'worldpop_constrained_2020': 'WorldPop constrained',
        'ghs_pop_2020': 'GHS-POP', 'meta_hrsl_2020': 'Meta high-resolution', 'worldpop_bottomup_2023': 'WorldPop bottom-up',
        'ours_embeddings': 'Learned: AlphaEarth', 'ours_covariates': 'Learned: buildings + night lights', 'ours_combined': 'Learned: combined',
        'equal': 'Equal population (no map)'}
log = open(os.path.join(D, 'e5_phone_maps.log')).read()
boot = json.load(open(os.path.join(D, 'e6_boot.json')))['phone']
rows = []
for kern in ('power', 'exp'):
    block = log.split(f'(a) gravity model fitted to phone mobility, kernel={kern}')[1].split('\n\n')[0]
    fits = {m.group(1): m.groups()[1:] for m in re.finditer(
        r'^\s+(\S+)\s+KL ([\d.]+) / ([\d.]+)\s+rank corr ([\d.]+) / ([\d.]+)\s+a=(-?[\d.]+)', block, re.M)}
    ce = dict((k, float(v)) for k, v in re.findall(r'(\S+) ([+-]\d+)', block.split('cross-entropy relative to the best map')[1].split(':', 1)[1]))
    for m, (kl1, kl2, rc1, rc2, a) in fits.items():
        med, lo, hi, pb = boot[kern][m]
        rows.append(dict(kernel=kern, map=m, name=NAME[m], ce_rel=ce[m], boot_median=med, boot_lo=lo, boot_hi=hi, p_best=pb,
                         kl_ituri=float(kl1), kl_nk=float(kl2), rho_ituri=float(rc1), rho_nk=float(rc2), a=float(a)))
df = pd.DataFrame(rows); df.to_csv(os.path.join(T, 'tableS1_phone_test.csv'), index=False)

with open(os.path.join(T, 'tableS1_phone_test.md'), 'w') as f:
    f.write('# Table S1. Outbreak-independent test of the population maps against phone mobility\n\n')
    f.write('A gravity model of where travellers from the two 2026 origin cohorts go was fitted separately with each population map to the '
            'Flowminder destination shares. Lower cross-entropy = closer to observed travel. Primary analysis: power-law kernel; '
            'exponential kernel as sensitivity.\n\n')
    for kern, lab in (('power', 'Power-law kernel (primary)'), ('exp', 'Exponential kernel (sensitivity)')):
        s = df[df.kernel == kern].sort_values('ce_rel')
        f.write(f'**{lab}**\n\n| Population map | Cross-entropy vs official (×1000) | Bootstrap median [90% interval] | P(best) | '
                f'KL, Ituri / North Kivu | Rank corr., Ituri / North Kivu | Population exponent a |\n|---|---|---|---|---|---|---|\n')
        for _, r in s.iterrows():
            iv = '—' if r['map'] == 'official_2019' else f'{r.boot_median:+.0f} [{r.boot_lo:+.0f}, {r.boot_hi:+.0f}]'
            f.write(f'| {r["name"]} | {r.ce_rel:+.0f} | {iv} | {r.p_best:.2f} | {r.kl_ituri:.3f} / {r.kl_nk:.3f} | '
                    f'{r.rho_ituri:.2f} / {r.rho_nk:.2f} | {"—" if r['map'] == "equal" else f"{r.a:.2f}"} |\n')
        f.write('\n')
    f.write('Intervals: destination zones resampled with replacement (B = 200), gravity refitted per map; differences relative to the '
            'official map in each resample. Only "equal population" has an interval excluding 0 (worse than official). Kernel '
            'parameters (D, g) are fitted per map; a is the exponent on destination population (undefined for equal population).\n')
print('saved tables/tableS1_phone_test.md, .csv')
