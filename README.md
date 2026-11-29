# How much does the population map matter for modeling the spread of Ebola?

BIOS 431 final project: report, code, data and figures.

The report is `report/report.pdf`. Its LaTeX source is `report/report.tex`.

## Contents

```
report/        report.tex, report.pdf, fig_model.tex (Figure 1, drawn in TikZ), references.bib
figures/       Figures 2–6 of the report (PNG, 300 dpi)
  supplementary/  Figures S1–S4 (made by the same analyses, not shown in the report)
tables/        Table S1 (phone test of the population maps; not shown in the report)
code/          all analysis and figure scripts (Python 3.12)
data/          inputs and analysis outputs (layout expected by the scripts; see "Data" below)
requirements.txt
```

## Rebuilding the report

```bash
cd report
latexmk -pdf report.tex          # pdflatex + bibtex; needs TikZ/pgfplots, natbib, cleveref, booktabs, makecell, placeins
```

## Regenerating figures and tables from the included results (minutes)

Run every command from this directory:

```bash
pip install -r requirements.txt
python code/fig2_outbreaks.py .            # -> figures/fig2_outbreaks.png
python code/fig3_map_vs_structure.py .     # -> figures/fig3_map_vs_structure.png
python code/fig4_severity.py .             # -> figures/fig4_severity.png
python code/fig5_invasion.py .             # -> figures/fig5_invasion.png (refits the invasion model, ~1 min)
python code/fig6_feature_coverage.py .     # -> figures/fig6_feature_coverage.png
python code/figS_where_and_forecasts.py .  # -> figures/supplementary/figS1, figS2
python code/figS_where_graphs.py .         # -> figures/supplementary/figS3
python code/tableS_phone_test.py .         # -> tables/tableS1_phone_test.{md,csv}
```

These commands reproduce the figures in `figures/` exactly. Figure S4 is made by `aef_umap.py` (see below), which needs the satellite tiles.

## Full analysis pipeline

The steps run in this order. The outputs of every step are already in `data/`, so any step can be rerun on its own. Random seeds are fixed in the scripts. Runtimes are for a 12-core laptop.

| # | Step | Command | Output (in `data/`) |
|---|---|---|---|
| 1 | Population per health zone from the six existing maps (needs the rasters listed under "External data") | `python code/zone_pop.py .` and `REGION=2026 python code/zone_pop.py .` | `zone_pop.csv`, `zone_pop_2026.csv` |
| 2 | Census-free maps: training labels, download satellite embeddings and covariates, train, apply to DRC (needs external data, ~4 GB; ~1 h) | `aef_labels.py`, `aef_download.py . PATH/aef_index.csv`, `cov_download.py`, `cov_stack.py`, `YEAR=2018\|2025 aef_train.py`, `aef_apply.py` | `aef/labels.gpkg`, `aef/cv_*.csv`, `aef/model_*.npz`, learned-map columns of `zone_pop*.csv` |
| 3 | Feature-space coverage of the census-free maps (needs step 2 tiles) | `python code/aef_umap.py .` | `aef/umap_embeddings.npz`, `aef/umap_check.log`, Figure S4 |
| 4 | Fit the SEIR model (structure S0) with each map | `REGION=2018\|2026 DIST=road python code/e2_seir.py .` | `e2_seir_*_road_fits.json`, `e2_seir_*_road.log` |
| 5 | Forecasts by map (S0, no importations; severity figure) | `REGION=2018\|2026 python code/e3_where_and_predict.py .` | `e3_2018.csv`, `e3_2026.csv`, `e3_*.log` |
| 6 | Fits and forecasts for structures S0–S3, all maps, both outbreaks (~5 min) | `WORKERS=9 python code/e4_structures.py .` | `e4/fits_*_S[0-3].json`, `e4/zones_*_S[0-3].csv`, `e4_structures.log` |
| 7 | Phone test of the maps (independent of the outbreaks) | `python code/e5_phone_maps.py .` | `e5_phone_maps.log` |
| 8 | Invasion-hazard model and pre-specified tests T1–T3 | `python code/e8_mobility_invasion.py .` | `e8_mobility.json`, `e8_mobility.log` |
| 9 | Invasion test robustness: refitted zone bootstrap and permutation (B = 500) | `WORKERS=12 B=500 python code/e8b_mobility_robust.py .` | `e8b_mobility_robust.npz`, `.log` |
| 10 | Invasion test excluding zones without phone data | `python code/e8c_nodata_sensitivity.py .` | `e8c_nodata_sensitivity.log` |
| 11 | Structure S4 (gravity–phone mixture) fits and bootstrap comparisons | `WORKERS=10 python code/e9_mix_seir.py .` | `e4/fits_*_S4.json`, `e9_mix_seir.log`, `e9b_boot_S4_S2.log` |
| 12 | S4 forecasts | `WORKERS=10 python code/e9c_sim_S4.py .` | `e4/zones_*_S4.csv` |
| 13 | Uncertainty: zone bootstrap (B = 2,000), refit bootstrap (B = 200), phone-test bootstrap (~1 h) | `REFIT=200 WORKERS=10 python code/e6_uncertainty.py .` | `e6_boot.json`, `e6_uncertainty.log` |
| 14 | Combinations of maps (~17 min) | `WORKERS=4 python code/e7_ensemble.py .` | `e7/summary.json`, `e7_ensemble.log` |

The scripts print their results. The `.log` files in `data/` are those printed results, saved with `python ... > data/<name>.log`.

Shared modules:
- `data_loader.py`: cases, populations and travel times.
- `seir_model.py`: the transmission model and its likelihood, structures S0–S4, and the simulator.
- `aef_lib.py`: helpers for the census-free maps.
- `journal_style.py`: figure style.

## Where the report's results come from

| Report item | Source |
|---|---|
| Figure 1 (model) | `report/fig_model.tex`. Kernel panel: 2026 S0/S1 fits with the GHS-POP map (`e4/fits_2026_S0.json`, `S1.json`). |
| Figure 2, map disagreement (2.4–2.7×) | `code/fig2_outbreaks.py`; `zone_pop*.csv` |
| Figure 3; forecast and structure comparisons | `e4/zones_*.csv`, `e6_boot.json`, `e4_structures.log`, `e9b_boot_S4_S2.log` |
| Figure 4 (severity) | `e3_*.csv` |
| Figure 5, Table 3, invasion tests | `e8_mobility.log`/`.json`, `e8b_mobility_robust.log`/`.npz`, `e8c_nodata_sensitivity.log` |
| S4 results | `e9_mix_seir.log`, `e9b_boot_S4_S2.log` |
| Phone test, equal-population comparison | `e5_phone_maps.log`, `e6_uncertainty.log` (Table S1) |
| Map combinations | `e7_ensemble.log` |
| Census-free map accuracy, Figure 6 | `aef/train_2018.log`, `aef/train_2025.log`, `aef/cv_*.csv`, `aef/umap_check.log`, `aef/umap_embeddings.npz` |
| Table 2 (parameters) | bounds and starting values in `code/seir_model.py` |

## Data

### Included

- **Case data:**
  - `data/extra/hdx2018_hz.csv`: 2018–20 outbreak. Daily cumulative confirmed and probable cases per health zone, from Ministry of Health bulletins via HDX (CC BY-IGO).
  - `data/extra/bvd2026_cases.csv`: 2026 outbreak. Daily cumulative cases per health zone, OCHA DRC via HDX (CC BY). The underlying data are the INRB-UMIE compilation of INSP situation reports. **INRB asks to be contacted before these data are used in a publication.**
  - `data/cases/ebola_drc.csv`: andersen-lab weekly compilation for 2018–20. It is read only by `zone_pop.py` for descriptive columns.
- **Mobility:**
  - `data/extra/fm_*_subscriber_days.csv`: Flowminder phone-based mobility from Vodacom call-detail records, 2026 (HDX, CC BY).
  - `data/extra/osrm_travel_time.csv`, `inrb_health_zones.geojson`: OSRM road travel times between health zones, built by INRB from OpenStreetMap.
- **Boundaries and official population:**
  - `data/zones/zs2019/`: OCHA DRC health zones, 2019 (CC BY-IGO).
  - `data/zones/pop_zs_2019_2020.xlsx`: Ministry of Health population per zone.
- **Census tables for the census-free maps:** `data/rwanda/`, `data/uga/`, `data/bdi/` (HDX cod-ps; CC BY-IGO).
- **Derived from large external files:**
  - `data/zone_pop*.csv`: populations per zone from all eight maps.
  - `data/aef/labels.gpkg`: training units with boundaries and population.
  - `data/aef/model_*.npz`, `cv_*.csv`, `umap_embeddings.npz`.
- **Analysis outputs:** everything else in `data/` (see the pipeline table).

### External (not included because of size; needed only for pipeline steps 1–3)

| File expected by the code | Source |
|---|---|
| `data/pop/worldpop_2019_1km_unadj.tif` | WorldPop, DRC 2019 1 km unconstrained UN-adjusted (hub.worldpop.org) |
| `data/pop/worldpop_2020_constrained.tif` | WorldPop, DRC 2020 constrained 100 m (hub.worldpop.org) |
| `data/pop/ghs/*.tif` | GHS-POP E2020 R2023A, 1 km Mollweide tiles R9–R10 × C20–C22 (ghsl.jrc.ec.europa.eu; doi:10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE) |
| `data/pop/meta/cod_general_2020.tif` | Meta/CIESIN high-resolution population, DRC 2020 (HDX "highresolutionpopulationdensitymaps-cod") |
| `data/pop/worldpop_bottomup_v4_4/...` | WorldPop/GRID3 DRC bottom-up v4.4; downloaded by `cov_download.py` |
| `data/aef/{2018,2025}/...` | AlphaEarth Foundations annual embeddings (Source Cooperative mirror; index at data.source.coop/tge-labs/aef/v1/annual/aef_index.csv); downloaded by `aef_download.py` |
| `data/cov/...` | WorldPop Global2 covariates; downloaded by `cov_download.py`, stacked by `cov_stack.py` |
| `data/{rwanda,uga}/shp/`, `data/bdi/gb_adm2.geojson`, `data/{rwanda,uga,bdi}/worldpop_constrained_2020.tif` | HDX cod-ab-rwa / cod-ab-uga, geoBoundaries BDI ADM2, WorldPop constrained 2020 (baselines in `aef_train.py`) |

## Notes

- Forecast simulations reuse the reproduction numbers fitted to the whole outbreak (see the report's Methods). They therefore predict where cases occur given the observed course of transmission, not when an outbreak ends.
- Everything in this directory was produced on 29 November 2026. It is a cleaned subset of the working project. Scripts for exploratory analyses that are not used in the report were left out.
