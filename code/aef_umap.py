"""Does our population model's training data cover DRC? UMAP of the model's input features (2025), AlphaEarth only vs AlphaEarth +
covariates (buildings, built-up, night lights), at unit level (mean features of the 668 training units and the 178 DRC health zones
of the 2026 region) and pixel level (random sample). Plus three numbers:
  - for each DRC zone, distance to the nearest training unit in feature space vs the training units' own nearest-neighbour
    distances (zones beyond the training 95th percentile are flagged as outside the training data);
  - domain classifier: cross-validated AUC for telling DRC pixels from training pixels (0.5 = indistinguishable);
  - Mantel-type correlation between feature distance and geographic distance among units.
Features standardised with the training pixels' mean/sd (as in aef_train.py).
usage: aef_umap.py ROOT -> figures/supplementary/figS4_feature_coverage_detail.png, data/aef/umap_embeddings.npz, data/aef/umap_check.log (stdout)
"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(v, '4')
import sys, importlib.util
import numpy as np, pandas as pd, geopandas as gpd
from scipy.spatial.distance import pdist, cdist
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
import umap
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R_ = sys.argv[1]; D_ = os.path.join(R_, 'data'); F_ = os.path.join(R_, 'figures', 'supplementary'); os.makedirs(F_, exist_ok=True); YEAR = 2025
spec = importlib.util.spec_from_file_location('aef_lib', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'aef_lib.py'))
al = importlib.util.module_from_spec(spec); spec.loader.exec_module(al)
rng = np.random.default_rng(0)

# ---- units ----
S = gpd.read_file(os.path.join(D_, 'aef/labels.gpkg'))
zp = pd.read_csv(os.path.join(D_, 'zone_pop_2026.csv'))
Z = gpd.read_file(os.path.join(D_, 'zones/zs2019/RDC_Zone_de_sante_04012019.shp')).set_index('ZSCode').loc[zp.ZSCode].reset_index()
east = Z.PROVINCE.isin(['Nord-Kivu', 'Ituri', 'Sud-Kivu']).values
Z['group'] = np.where(east, 'DRC east (Kivu, Ituri)', 'DRC north (Tshopo, Uele, Ubangi)')
Z['logdens'] = np.log10(zp.worldpop_bottomup_2023.clip(lower=1) / zp.area_km2)
S['group'] = S.country.map({'RWA': 'Rwanda', 'UGA': 'Uganda', 'BDI': 'Burundi'}); S['logdens'] = np.log10(S['pop'] / S.area_km2)
U = pd.concat([S[['group', 'logdens', 'geometry']], Z[['group', 'logdens', 'geometry']].set_crs(Z.crs).to_crs(S.crs)], ignore_index=True)
U = gpd.GeoDataFrame(U, geometry='geometry', crs=S.crs); train = np.r_[np.ones(len(S), bool), np.zeros(len(Z), bool)]

# ---- pixels (sampled) with unit index ----
Xs, us = [], []
keep = {'Rwanda': 0.1, 'Burundi': 0.1, 'Uganda': 0.0125}
for g, k in list(keep.items()) + [('DRC east (Kivu, Ituri)', 0.004), ('DRC north (Tshopo, Uele, Ubangi)', 0.002)]:
    idx = np.where(U.group == g)[0]; X, u, _ = al.collect(R_, YEAR, U.iloc[idx], keep=k, cov=True); Xs.append(X); us.append(idx[u])
X, u = np.concatenate(Xs), np.concatenate(us); del Xs
EMB, COV = X[:, :64], al.cov_features(X[:, 64:]); BOTH = np.hstack([EMB, COV])
istr = train[u]
print(f'{len(u)} sampled pixels ({istr.sum()} training, {(~istr).sum()} DRC); covariates missing for {COV[:, -1].mean():.4f}')

def standardise(B):
    mu, sd = B[istr].mean(0), B[istr].std(0) + 1e-6; return (B - mu) / sd
FS = {'AlphaEarth only (64)': standardise(EMB), 'AlphaEarth + covariates (74)': standardise(BOTH)}

GROUPS = ['Rwanda', 'Burundi', 'Uganda', 'DRC east (Kivu, Ituri)', 'DRC north (Tshopo, Uele, Ubangi)']
GC = dict(zip(GROUPS, ['#2a78d6', '#1baf7a', '#eda100', '#eb6834', '#e87ba4']))
cent = U.to_crs(6933).geometry.centroid; GEO = np.c_[cent.x, cent.y] / 1e3
emb_out = {}
for name, B in FS.items():
    M = np.vstack([np.bincount(u, B[:, j], minlength=len(U)) for j in range(B.shape[1])]).T / np.maximum(np.bincount(u, minlength=len(U)), 1)[:, None]
    ok = np.bincount(u, minlength=len(U)) > 0
    # nearest training unit
    dtr = cdist(M[train & ok], M[train & ok]); np.fill_diagonal(dtr, np.inf); nn_tr = dtr.min(1); thr = np.percentile(nn_tr, 95)
    nn_drc = cdist(M[~train & ok], M[train & ok]).min(1); drc_idx = np.where(~train & ok)[0]
    out = nn_drc > thr
    print(f'\n== {name}')
    print(f'  unit level: training nearest-neighbour distance median {np.median(nn_tr):.2f}, 95th pct {thr:.2f}; DRC zones median {np.median(nn_drc):.2f}; '
          f'{out.sum()} of {len(nn_drc)} DRC zones beyond the training 95th percentile '
          f'(east {out[east[drc_idx - len(S)]].sum()}/{east.sum()}, north {out[~east[drc_idx - len(S)]].sum()}/{(~east).sum()})')
    worst = np.argsort(-nn_drc)[:8]
    print('  farthest DRC zones from any training unit: ' + ', '.join(f'{zp.Nom[drc_idx[i] - len(S)]} ({zp.PROVINCE[drc_idx[i] - len(S)]}) {nn_drc[i] / thr:.1f}x' for i in worst))
    # domain classifier (pixels; balanced subsample)
    a = rng.choice(np.where(istr)[0], 20000, replace=False); b = rng.choice(np.where(~istr)[0], 20000, replace=False); ii = np.r_[a, b]
    auc = cross_val_score(LogisticRegression(max_iter=2000), B[ii], istr[ii], cv=5, scoring='roc_auc').mean()
    ii2 = np.r_[rng.choice(np.where(istr)[0], 20000, replace=False), rng.choice(np.where((~istr) & east[np.clip(u - len(S), 0, None)])[0], 20000, replace=False)]
    auc_e = cross_val_score(LogisticRegression(max_iter=2000), B[ii2], istr[ii2], cv=5, scoring='roc_auc').mean()
    print(f'  pixel domain classifier AUC (training vs DRC, 0.5 = indistinguishable): all DRC {auc:.2f}; eastern DRC only {auc_e:.2f}')
    # reference: how separable are the training countries from each other (Uganda vs Rwanda+Burundi = the leave-one-country-out
    # setting whose transfer error we measured), and how far are Uganda's units from Rwanda/Burundi units?
    gpx = U.group.values[u]
    def auc_pair(m1, m2):
        a1 = rng.choice(np.where(m1)[0], min(20000, m1.sum()), replace=False); a2 = rng.choice(np.where(m2)[0], min(20000, m2.sum()), replace=False)
        jj = np.r_[a1, a2]; yy = np.r_[np.ones(len(a1), bool), np.zeros(len(a2), bool)]
        return cross_val_score(LogisticRegression(max_iter=2000), B[jj], yy, cv=5, scoring='roc_auc').mean()
    print(f'  reference AUCs: Rwanda vs Burundi {auc_pair(gpx == "Rwanda", gpx == "Burundi"):.2f}; '
          f'Uganda vs Rwanda+Burundi {auc_pair(gpx == "Uganda", np.isin(gpx, ["Rwanda", "Burundi"])):.2f}')
    ug = (U.group.values == 'Uganda') & ok; rb = np.isin(U.group.values, ['Rwanda', 'Burundi']) & ok
    d_rb = cdist(M[rb], M[rb]); np.fill_diagonal(d_rb, np.inf); thr_rb = np.percentile(d_rb.min(1), 95)
    rug, rdrc = np.median(cdist(M[ug], M[rb]).min(1)) / thr_rb, np.median(nn_drc) / thr
    print(f'  reference: Uganda districts beyond the Rwanda+Burundi 95th percentile: {(cdist(M[ug], M[rb]).min(1) > thr_rb).sum()} of {ug.sum()} '
          f'(median distance {np.median(cdist(M[ug], M[rb]).min(1)) / thr_rb:.1f}x the threshold; DRC zones vs all training: {np.median(nn_drc) / thr:.1f}x)')
    # Mantel-type: feature distance vs geographic distance
    for lab, m_ in (('training units', train & ok), ('DRC zones', ~train & ok)):
        r_, _ = spearmanr(pdist(M[m_]), pdist(GEO[m_])); print(f'  feature distance vs geographic distance, {lab}: Spearman {r_:.2f}')
    # UMAPs
    um_u = umap.UMAP(n_neighbors=25, min_dist=0.3, random_state=0).fit_transform(M[ok])
    pix = np.concatenate([rng.choice(np.where(U.group.values[u] == g)[0], min(15000, (U.group.values[u] == g).sum()), replace=False) for g in GROUPS])
    um_p = umap.UMAP(n_neighbors=30, min_dist=0.2, random_state=0).fit_transform(B[pix])
    emb_out[name] = (um_u, ok, um_p, pix, out.sum(), len(nn_drc), rug, rdrc)

# ---- save embeddings for other figure styles (aef_umap_journal.py) ----
sv = {'groups_unit': U.group.values.astype(str), 'train': train, 'logdens': U.logdens.values, 'u': u}
for k_, (name, v) in enumerate(emb_out.items()):
    um_u, ok, um_p, pix, nout, ndrc, rug, rdrc = v
    sv.update({f'name{k_}': np.array(name), f'um_u{k_}': um_u, f'ok{k_}': ok, f'um_p{k_}': um_p, f'pix{k_}': pix,
               f'stats{k_}': np.array([nout, ndrc, rug, rdrc], float)})
np.savez_compressed(os.path.join(D_, 'aef', 'umap_embeddings.npz'), **sv)

# ---- figure ----
INK, INK2, MUTED, SURF = '#0b0b0b', '#52514e', '#898781', '#fcfcfb'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica Neue', 'Arial', 'DejaVu Sans'], 'font.size': 9, 'text.color': INK,
                     'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'figure.dpi': 200})
fig = plt.figure(figsize=(13.5, 8.6), layout='constrained'); sf = fig.subfigures(2, 1)
from matplotlib.colors import LinearSegmentedColormap
SEQ = LinearSegmentedColormap.from_list('seq', ['#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
for row, (name, (um_u, ok, um_p, pix, nout, ndrc, rug, rdrc)) in enumerate(emb_out.items()):
    sf[row].suptitle(f'{name}:  {nout} of {ndrc} DRC zones lie beyond the training data (median {rdrc:.1f}x the 95th-percentile neighbour distance) — '
                     f'about as far as Uganda lies from Rwanda + Burundi ({rug:.1f}x), where the held-out error was measured',
                     x=0.005, ha='left', fontsize=9, fontweight='bold')
    axs = sf[row].subplots(1, 3)
    g = U.group.values[ok]; tr = train[ok]
    for gg in GROUPS:
        m_ = g == gg; axs[0].scatter(um_u[m_, 0], um_u[m_, 1], s=14 if gg.startswith('DRC') else 9, color=GC[gg], marker='D' if gg.startswith('DRC') else 'o',
                                     edgecolors=SURF, linewidths=0.5, alpha=0.9, label=gg)
    axs[0].set_title('Units, by country / region', loc='left', fontsize=9)
    sc = axs[1].scatter(um_u[:, 0], um_u[:, 1], c=U.logdens.values[ok], cmap=SEQ, s=np.where(tr, 9, 14), marker='o', edgecolors=np.where(tr, SURF, INK), linewidths=np.where(tr, 0.4, 0.6), vmin=0.5, vmax=3.5)
    cb = plt.colorbar(sc, ax=axs[1], shrink=0.7); cb.set_label('people per km² (log10; DRC: bottom-up map)', fontsize=7.5); cb.outline.set_visible(False)
    axs[1].set_title('Units, by population density (DRC zones outlined)', loc='left', fontsize=9)
    gp = U.group.values[u][pix]
    for gg in GROUPS:
        m_ = gp == gg; axs[2].scatter(um_p[m_, 0], um_p[m_, 1], s=0.6, color=GC[gg], alpha=0.35, lw=0, rasterized=True)
    axs[2].set_title('160 m pixels (15,000 per group)', loc='left', fontsize=9)
    for ax in axs: ax.set_xticks([]); ax.set_yticks([]); [ax.spines[s].set_visible(False) for s in ax.spines]
fig.legend(handles=[Line2D([], [], marker='D' if gg.startswith('DRC') else 'o', ls='', color=GC[gg], ms=6, label=gg) for gg in GROUPS],
           loc='outside lower center', ncol=5, frameon=False, fontsize=8.5)
fig.suptitle('Does the training data (Rwanda, Burundi, Uganda) cover DRC? UMAP of the population model’s input features, 2025',
             x=0.005, ha='left', fontsize=11, fontweight='bold')
fig.savefig(os.path.join(F_, 'figS4_feature_coverage_detail.png')); plt.close(fig)
print('\nsaved figures/supplementary/figS4_feature_coverage_detail.png')
