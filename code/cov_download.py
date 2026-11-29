"""Download WorldPop Global2 covariates (100 m, per country; hub.worldpop.org REST API) for DRC, Rwanda, Uganda, Burundi,
and the WorldPop/GRID3 bottom-up DRC population v4.4 (CC BY 4.0).
Covariates: Google / Microsoft building count and total area, Google mean building area (BCB variant), VIIRS night lights
(flares filtered; 2018 and 2023), built-up surface and volume (2018 and 2025).
usage: cov_download.py ROOT -> data/cov/{ISO}/*.tif, data/pop/worldpop_bottomup_v4_4/
"""
import os, sys, json, zipfile, urllib.request
from concurrent.futures import ThreadPoolExecutor

R_ = sys.argv[1]; OUT = os.path.join(R_, 'data', 'cov')
WANT = {'G2_GL_PAT_BCB': ['count', 'total_area', 'mean_area'], 'G2_MS_PAT_BCB': ['count', 'total_area'],
        'G2_NT_Lights_F': ['2018', '2023'], 'G2_NT_lights': ['2018', '2023'], 'G2_BUILT_S': ['_2018', '_2025'],
        'G2_BUILT_V': ['_2018', '_2025']}   # distance to roads dropped (DRC file 823 MB, too slow)
jobs = []
for iso in ('COD', 'RWA', 'UGA', 'BDI'):
    for alias, keys in WANT.items():
        try: d = json.load(urllib.request.urlopen(f'https://hub.worldpop.org/rest/data/covariates/{alias}?iso3={iso}', timeout=60))['data']
        except Exception as e: print('no listing', alias, iso, e); continue
        files = [f for x in d for f in (x.get('files') or [])]
        for k in keys:
            hit = [f for f in files if (f'_{k}_' in f or k in os.path.basename(f))]
            if alias == 'G2_GL_PAT_BCB' and k == 'mean_area': hit = [f for f in hit if 'mean_area' in f]
            if hit: jobs.append((iso, hit[0]))
            else: print('missing', alias, iso, k)
jobs = list(dict.fromkeys(jobs))
# night lights: keep the flare-filtered series if present, else the plain one
have_f = {iso for iso, f in jobs if 'nvf' in f}
jobs = [(iso, f) for iso, f in jobs if not ('viirs' in f and 'nvf' not in f and iso in have_f)]
print(f'{len(jobs)} covariate files', flush=True)

def get(job):
    iso, url = job; dst = os.path.join(OUT, iso, os.path.basename(url))
    if os.path.exists(dst): return 'skip'
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for a in range(3):
        try:
            urllib.request.urlretrieve(url, dst + '.part'); os.replace(dst + '.part', dst); return 'ok'
        except Exception as e: err = e
    return f'FAILED {url}: {err}'

with ThreadPoolExecutor(6) as ex:
    for (iso, url), r in zip(jobs, ex.map(get, jobs)): print(f'  {r:<5} {iso} {os.path.basename(url)}', flush=True)

# bottom-up DRC population v4.4
P = os.path.join(R_, 'data', 'pop', 'worldpop_bottomup_v4_4'); os.makedirs(P, exist_ok=True)
z = os.path.join(P, 'COD_population_v4_4_gridded.zip')
if not os.path.exists(z):
    urllib.request.urlretrieve('https://data.worldpop.org/repo/wopr/COD/population/v4.4/COD_population_v4_4_gridded.zip', z + '.part'); os.replace(z + '.part', z)
with zipfile.ZipFile(z) as f:
    print('v4.4 zip contents:', [(i.filename, i.file_size) for i in f.infolist()])
    f.extractall(P)
print('done')
