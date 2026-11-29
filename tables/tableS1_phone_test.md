# Table S1. Outbreak-independent test of the population maps against phone mobility

A gravity model of where travellers from the two 2026 origin cohorts go was fitted separately with each population map to the Flowminder destination shares. Lower cross-entropy = closer to observed travel. Primary analysis: power-law kernel; exponential kernel as sensitivity.

**Power-law kernel (primary)**

| Population map | Cross-entropy vs official (×1000) | Bootstrap median [90% interval] | P(best) | KL, Ituri / North Kivu | Rank corr., Ituri / North Kivu | Population exponent a |
|---|---|---|---|---|---|---|
| Official (Ministry of Health) | +0 | — | 0.47 | 0.396 / 0.910 | 0.78 / 0.62 | 0.69 |
| WorldPop bottom-up | +48 | +43 [-53, +197] | 0.10 | 0.377 / 0.978 | 0.76 / 0.61 | 0.10 |
| Learned: AlphaEarth | +53 | +47 [-42, +196] | 0.03 | 0.385 / 0.975 | 0.76 / 0.61 | 0.09 |
| Learned: buildings + night lights | +56 | +55 [-38, +212] | 0.01 | 0.385 / 0.978 | 0.76 / 0.62 | 0.06 |
| WorldPop constrained | +59 | +56 [-262, +242] | 0.17 | 0.403 / 0.963 | 0.76 / 0.63 | 0.16 |
| Learned: combined | +60 | +59 [-27, +191] | 0.03 | 0.389 / 0.977 | 0.76 / 0.62 | 0.03 |
| Meta high-resolution | +66 | +69 [-223, +239] | 0.01 | 0.415 / 0.957 | 0.75 / 0.63 | 0.17 |
| GHS-POP | +74 | +75 [-245, +327] | 0.16 | 0.403 / 0.977 | 0.75 / 0.63 | 0.12 |
| WorldPop 1 km | +89 | +74 [-154, +276] | 0.03 | 0.417 / 0.979 | 0.76 / 0.63 | 0.02 |
| Equal population (no map) | +119 | +124 [+27, +280] | 0.00 | 0.452 / 0.973 | 0.76 / 0.62 | — |

**Exponential kernel (sensitivity)**

| Population map | Cross-entropy vs official (×1000) | Bootstrap median [90% interval] | P(best) | KL, Ituri / North Kivu | Rank corr., Ituri / North Kivu | Population exponent a |
|---|---|---|---|---|---|---|
| Official (Ministry of Health) | +0 | — | 0.34 | 0.541 / 0.913 | 0.77 / 0.62 | 0.57 |
| WorldPop constrained | +22 | +2 [-245, +233] | 0.14 | 0.535 / 0.941 | 0.76 / 0.63 | 0.23 |
| Meta high-resolution | +27 | +7 [-227, +227] | 0.08 | 0.548 / 0.933 | 0.76 / 0.63 | 0.25 |
| WorldPop bottom-up | +35 | +32 [-71, +140] | 0.10 | 0.520 / 0.969 | 0.76 / 0.62 | 0.11 |
| GHS-POP | +40 | +23 [-269, +275] | 0.23 | 0.536 / 0.958 | 0.76 / 0.63 | 0.19 |
| Learned: AlphaEarth | +43 | +36 [-46, +163] | 0.03 | 0.528 / 0.969 | 0.76 / 0.62 | 0.07 |
| Learned: buildings + night lights | +45 | +47 [-47, +154] | 0.04 | 0.523 / 0.976 | 0.76 / 0.62 | 0.02 |
| Learned: combined | +48 | +45 [-44, +152] | 0.02 | 0.528 / 0.973 | 0.76 / 0.62 | 0.01 |
| WorldPop 1 km | +66 | +47 [-162, +254] | 0.03 | 0.555 / 0.965 | 0.76 / 0.63 | 0.09 |
| Equal population (no map) | +85 | +93 [+27, +220] | 0.00 | 0.565 / 0.974 | 0.76 / 0.62 | — |

Intervals: destination zones resampled with replacement (B = 200), gravity refitted per map; differences relative to the official map in each resample. Only "equal population" has an interval excluding 0 (worse than official). Kernel parameters (D, g) are fitted per map; a is the exponent on destination population (undefined for equal population).
