# A GIS and ML-Based Land Parcel Valuation System for Decision Support

**Gölbaşı Land Intelligence** · CME434 Geographic Information Systems<br>
Department of Computer Engineering, Karabük University<br>
Supervisor · **Dr. Öğr. Üyesi Sohaib K. M. Abujayyab**

## Project team

| Member | Student number |
|---|---|
| Mouad FADIL | 2210205570 |
| Mamadou Thiandoum | 2010205663 |
| Ezzaldeen SHARAHA | 2010205642 |
| Abdulmalek Alghazawi | 2010205529 |

The team approved these four README entries for publication. Mouad FADIL will be the sole GitHub repository owner. The other team members may participate as collaborators. [Assigned responsibilities and contribution records](docs/TEAM_RESPONSIBILITIES.md)

| Release links | Status |
|---|---|
| GitHub | Pending reviewed publication |
| Hosted application | Pending deployment and HTTPS acceptance |
| Zenodo DOI | Pending approved release and archive |

The project models advertised land asking prices in Gölbaşı, Ankara. The approved analytical dataset contains 289 manually collected *Satılık Arsa* listings and 151 fields, 11 observations below the assignment minimum. The records represent advertisements with provisional location pins. The application offers research and buyer decision support. Its estimates are guidance only and carry no official appraisal status.

## Methods and results

Five advertised parcel attributes, ten remote-sensing and terrain variables and seven OSM accessibility variables were prepared. Raster predictors use valid-area-weighted means in a 150 m buffer. Projected accessibility distances are to the closest point on the actual geometry in EPSG:32636. The reduced model excludes built-up change, hospital distance and park distance. See the [feature dictionary](evidence/feature_dictionary.json) and [GIS processing notes](docs/GIS_PROCESSING.md).

Random Forest, XGBoost and LightGBM were compared with raw and log targets and 22- and 19-predictor configurations. Five outer spatial folds built from 5 km blocks with related-listing groups and a 1 km buffer provided held-out evaluation. Three spatial inner folds handled tuning and fitting of preprocessing. The 19-predictor log LightGBM was refitted on all 289 observations. Predictions apply the exponential without a smearing correction.

| Pooled held-out evaluation | R² | RMSE (TL/m²) | MAE (TL/m²) |
|---|---:|---:|---:|
| Nested model selector | 0.156 | 18,977.38 | 8,307.46 |
| Fixed LightGBM 19/log arm | 0.173 | 18,782.48 | 8,103.97 |
| Split-training median | −0.185 | 22,485.47 | 11,510.59 |

Spatial generalization is modest. The fixed arm scores describe the arm evaluated across the five held-out folds. The final fitted object has no separate independent test set. Nighttime radiance, centre distance and Emsal were the strongest grouped held-out SHAP predictors on the log scale. Global Moran’s I for raw site-mean asking price was 0.385 at k=8 (p=0.0001, 9,999 permutations). Exact site diagnostics are private.

![Pooled spatial model comparison](figures/model_comparison.png)

## Valuation maps and Web GIS

The 30 m district grid contains 1,683,331 district cells, of which 1,682,738 met the 95% weighted coverage rule and 355,519 passed the conservative support mask. The district medians for the baseline (1,500 m²/Emsal 0.15), matched Emsal (1,500 m²/0.20) and limited-support compact parcel (1,000 m²/0.30) were 2,331.55, 2,352.99 and 2,436.86 TL/m². All use Konut, Gabari 6.50 and Müstakil Tapulu reference attributes. Scenario indexes use their complete district median; the fixed index shares the baseline denominator. Masked maps retain the same denominator for comparisons. Emsal scenarios measure responses of the fitted model.

![Public-mode interactive Gölbaşı valuation map](figures/02-interactive-gis-map.png)

![Public-mode district price index](figures/08-land-price-index.png)

The public candidate has ten pages for exploration, hypothetical grid search, individual prediction, price guidance, scenario simulation and scientific documentation. The private academic V2 supports approved observation inspection and session-isolated updates. The earlier application is preserved with its own local runner and tests. The public gateway serves Leaflet, raster tiles and Streamlit over one origin. Online OSM is optional and off by default.

## Install and run

Use Python 3.14 with compatible native OpenMP. The macOS launcher can use the OpenMP library bundled in the pinned scikit-learn wheel, or a verified system library through `GOLBASI_OMP_DIR`. Linux uses libgomp.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
./run-local.sh -m pytest -q
./run-local.sh -m webgis.gateway --port 8778 --assets "$ASSET_PACK" --runtime "$RUN_STATE"
```

Open `http://127.0.0.1:8778` after obtaining the authorized pack. See [data access](docs/DATA_ACCESS.md) for its allowlist and [reproduction](docs/REPRODUCIBILITY.md) for exact commands, browser checks and notebooks. A public source download can run fixture and aggregate checks. Exact scientific reproduction requires separately authorized research inputs.

| Directory | Purpose |
|---|---|
| `app/` | Streamlit, Folium, native browser bridge, gateway and on-demand raster tiles |
| `src/golbasi/` | Spatial sources and folds, learning and evaluation, mapping and validation |
| `science/` | Authorized GIS integration, spatial statistics, readiness, generation and map validation |
| `configs/` | Search, scenarios and runtime file contract |
| `evidence/`, `figures/` | Aggregate evaluation and reviewed, non-listing visual evidence |
| `notebooks/`, `tests/` | Executable examples, acceptance and release validation |
| `docs/` | Data, source attribution and reproducibility |

The team’s original source code is available under the MIT License. [MIT License](LICENSE)

Third-party software, research inputs and derived GIS assets have separate licensing and attribution requirements. [Source attribution](docs/SOURCE_ATTRIBUTION.md)
