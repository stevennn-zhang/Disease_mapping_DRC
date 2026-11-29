"""Shared inputs for the outbreak models: zone populations, travel times and daily case counts.
Same processing as e1_daily.py (reporting gaps interpolated; revisions made non-decreasing).
load(root, region='2018'|'2026', dist='road'|'euclid', zones=None, casedef=None) -> dict
"""
import os, unicodedata
import numpy as np, pandas as pd, geopandas as gpd

norm = lambda s: unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower().replace('-', '').replace(' ', '').replace("'", '')


def load(root, region='2018', dist='road', zones=None, casedef=None, interp=True):
    D_ = os.path.join(root, 'data'); zones = zones or region
    END = pd.Timestamp('2020-01-26' if region == '2018' else '2026-11-11')
    zp = pd.read_csv(os.path.join(D_, 'zone_pop.csv' if zones == '2018' else 'zone_pop_2026.csv')); n = len(zp)
    SRC = [s for s in zp.columns if s.startswith(('official', 'worldpop', 'ghs', 'meta', 'ours'))]

    if dist == 'road':                                                  # OSRM travel time (minutes), INRB build
        nz = lambda s: norm(s).replace('.', '').replace('(', '').replace(')', '')
        t = pd.read_csv(os.path.join(D_, 'extra/osrm_travel_time.csv'), index_col=0)
        r_ = {nz(x): i for i, x in enumerate(t['nom'])}; M = t.iloc[:, 1:].values.astype(float)
        Zo = gpd.read_file(os.path.join(D_, 'zones/zs2019/RDC_Zone_de_sante_04012019.shp')).set_index('ZSCode').loc[zp.ZSCode]
        gi = gpd.read_file(os.path.join(D_, 'extra/inrb_health_zones.geojson'))[['nom', 'geometry']]
        pts = gpd.GeoDataFrame(geometry=Zo.geometry.representative_point().values, crs=Zo.crs)
        sj = gpd.sjoin(pts, gi, how='left', predicate='within')['nom']; sj = sj[~sj.index.duplicated()]
        ridx = []
        for i, nm in enumerate(zp.Nom):
            k = r_.get(nz(nm), r_.get(nz(sj.iloc[i])) if isinstance(sj.iloc[i], str) else None)
            assert k is not None, f'no travel-time row for {nm}'; ridx.append(k)
        dm = M[np.ix_(ridx, ridx)]
        dm = np.where(np.isnan(dm), dm.T, dm); dm = np.where(np.isnan(dm), np.nanmax(dm), dm); dm = (dm + dm.T) / 2
    else:                                                               # straight-line km between zone centroids
        Z = gpd.read_file(os.path.join(D_, 'zones/zs2019/RDC_Zone_de_sante_04012019.shp')).set_index('ZSCode').loc[zp.ZSCode].reset_index()
        c = Z.to_crs(32735).geometry.centroid; xy = np.c_[c.x, c.y] / 1e3
        dm = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))

    if region == '2026':                                                # confirmed cases, joined on official zone codes
        d = pd.read_csv(os.path.join(D_, 'extra/bvd2026_cases.csv'), low_memory=False)
        d = d[(d.location_level == 3) & (d.measure == 'cases') & (d.case_classification == 'confirmed')].copy()
        d['k'] = d.location_code.str[:6] + 'ZS' + d.location_code.str[6:]; d['date'] = pd.to_datetime(d.reference_date); d['tot'] = d.value
        keys = list(zp.ZSCode); d = d[d.k.isin(keys)]
    else:                                                               # Ministry of Health daily bulletins (HDX)
        keys = [norm(x) for x in zp.Nom]
        alias = {'kayina': 'kayna', 'rwampara(bunia)': 'rwampara', 'mangurujipa': 'manguredjipa', 'nyankunde': 'nyakunde'}
        d = pd.read_csv(os.path.join(D_, 'extra/hdx2018_hz.csv')).iloc[1:]; d['date'] = pd.to_datetime(d.report_date)
        prob = 0 if casedef == 'confirmed' else pd.to_numeric(d.probable_cases, errors='coerce').fillna(0)
        d['tot'] = pd.to_numeric(d.confirmed_cases, errors='coerce').fillna(0) + prob
        d['k'] = [alias.get(norm(z), norm(z)) for z in d.health_zone]; d = d[d.k.isin(keys) & (d.date <= END)]
    cum = d.groupby(['date', 'k']).tot.sum().unstack().reindex(columns=keys).ffill().fillna(0)
    days = pd.date_range(cum.index.min(), END, freq='D')
    cum = cum.reindex(days).interpolate(method='time').ffill().round() if interp else cum.reindex(days).ffill()
    cum = pd.DataFrame(np.minimum.accumulate(cum.values[::-1], 0)[::-1], index=days, columns=keys)
    daily = np.diff(np.r_[np.zeros((1, n)), cum.values], axis=0).T     # zones x days (day 0 = cases before the series)
    rep_day = days.isin(d.date.unique()); scored = rep_day & np.r_[True, rep_day[:-1]]   # reported days that follow a reported day
    return dict(zp=zp, SRC=SRC, dist=dm, daily=daily, days=days, scored=scored, n=n, region=region, distkind=dist)
