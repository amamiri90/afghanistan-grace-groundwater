# Afghanistan groundwater from GRACE and GRACE-FO, 2002-2026

Data and code for the paper

> Amiri, A.M. Groundwater, glacier ice or dry soil? GRACE storage loss in Afghanistan's five river basins, 2002-2026. Manuscript prepared for *Journal of Hydrology: Regional Studies*.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25610029.svg)](https://doi.org/10.5281/zenodo.25610029)

The study splits the loss of water storage in the Kabul, Panj-Amu, Northern, Harirud-Murghab and Helmand basins into soil and snow, glacier ice and groundwater. It uses four GRACE solutions and five land-surface models (20 combinations), a trend test that allows for the persistence of the series, and water levels in wells as an independent check.

## Run it

Python 3.10 or later. Everything needed is in this repository; nothing is downloaded and no login is needed.

```
python -m pip install -r requirements.txt
python afghanistan_groundwater.py     # about 1 minute: all trends, Figures 1-5
python wells_and_checks.py            # about 40 seconds: wells and other checks, Figure 6, S1, S2, graphical abstract
python make_kmz.py                    # basins and wells for Google Earth
```

The scripts write to `results/`, which already holds the files of the paper. The random draws have a fixed seed, so a new run gives the same numbers.

## Files

| File | What it is |
|---|---|
| `afghanistan_groundwater.py` | storage budget, trends, uncertainty, leakage tests, checks against the Kabul wells, InSAR and rainfall |
| `wells_and_checks.py` | DACAAR wells, the drop between the two missions, surface water, permanent snow, soil depth of the Catchment model |
| `make_kmz.py` | study area and wells as KMZ |
| `earth_engine_basin_means.js` | Google Earth Engine script behind `data/afghanistan_basin_storage_gee.csv` |
| `prepare/` | how the other input files were cut from the global data sets |
| `data/` | input files, cut to Afghanistan; sources, licences and citations in `data/SOURCES.txt` |
| `results/` | tables (CSV) and figures (PDF; the scripts also write PNG copies) |

## Where each table and figure of the paper comes from

| Paper | File in `results/` |
|---|---|
| Table 1, basins | `basins.csv` |
| Table 3, groundwater trends | `groundwater_summary.csv`; every combination in `trends_all_combinations.csv` |
| Table 4, budget by period | `budget_by_period.csv`, `change_between_periods.csv` |
| Table 5, one choice fixed at a time | `by_choice_before_and_after.csv`, `since_2018_by_land_model.csv`, `since_2018_by_grace_solution.csv` |
| Table 6, wells against GRACE | `wells_by_basin.csv`, `wells_against_grace.csv`, `long_hydrographs.csv` |
| Section 4.4, drop between the missions | `drop_between_the_missions.csv`, `wells_2017_to_2018.csv`, `storage_by_year.csv` |
| Section 4.5, change of slope | `change_of_slope.csv`, `change_of_slope_national.csv` |
| Figures 1-6 | `Figure_1` to `Figure_6` |
| Table S1, false alarms of the trend tests | `false_alarms_at_5pct.csv` |
| Table S2, sensitivity | `sensitivity.csv` |
| Table S3, change of slope | `change_of_slope.csv`, `change_of_slope_national.csv` |
| Tables S4 and S5, leakage and spatial support | `leakage_test.csv`, `spatial_support.csv` |
| Table S6, rainfall | `rainfall_change_pct.csv` |
| Table S7, soil depth of the Catchment model | `clsm_root_zone.csv` |
| Table S8, surface water | `surface_water_bounds.csv` |
| Table S9, permanent snow | `era5land_permanent_snow.csv`, `summer_snow.csv` |
| Table S10, wells by season and start | `wells_by_basin.csv` |
| Table S11, drop between the missions | `drop_between_the_missions.csv` |
| Table S12, storage by year | `storage_by_year.csv` |
| Table S13, printed hydrographs | `wells_2017_to_2018.csv`, `long_hydrographs.csv` |
| Figures S1 (rainfall) and S2 (Kabul wells) | `Figure_S1`, `Figure_S2` |
| Kabul wells and InSAR | `kabul_wells_and_insar.csv` |
| Monthly series behind all figures | `basin_series_mm.csv` |

Units are millimetres of water over the basin, and cubic kilometres for the five basins together. Negative trends are losses.

## Use with care

- The groundwater term is a residual. Surface water, errors of the land models and leakage from outside a basin remain in it.
- The five basins are smaller than, or close to, the resolution of GRACE; only the Helmand is clearly larger.
- Glacier mass balance ends in 2024. The years 2025 and 2026 are assumed to equal the mean of 2015-2024.
- Map lines delineate study areas and do not necessarily depict accepted national boundaries.

## Licence and citation

The code is under the MIT licence (`LICENSE`). The input data stay under the terms of their providers (`data/SOURCES.txt`): please cite the providers as well as this repository (`CITATION.cff`).

Contact: Ali Muslim Amiri, ORCID [0009-0007-6280-8899](https://orcid.org/0009-0007-6280-8899)
