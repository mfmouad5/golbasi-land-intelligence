# Gölbaşı Land Intelligence

**A GIS and ML-Based Land Parcel Valuation System for Decision Support**<br>
CME434 Geographic Information Systems · Department of Computer Engineering, Karabük University<br>
**Supervisor · Dr. Öğr. Üyesi Sohaib K. M. Abujayyab**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://golbasi-land-intelligence.streamlit.app/)
[![Zenodo DOI pending](https://img.shields.io/badge/Zenodo-DOI%20pending-1682D4)](#zenodo-doi)

Gölbaşı Land Intelligence estimates **land asking price in TL/m²** and maps reference-parcel price indexes for Gölbaşı, Ankara. The interactive workspace supports point valuation, fair-price comparison, GIS feature inspection, scenario comparison, and budget-filtered search over hypothetical grid cells. It provides academic decision support. Predictions are guidance and do not constitute an official appraisal.

| Interactive valuation map | Land price index |
| --- | --- |
| ![Interactive Gölbaşı map showing the modeled asking-price raster](figures/02-interactive-gis-map.png) | ![Gölbaşı median-100 price-index raster in the Web GIS](figures/08-land-price-index.png) |

The screenshots show the approved valuation and index surfaces in the reference-parcel viewer. Map context uses data from © OpenStreetMap contributors (ODbL). [OpenStreetMap attribution](https://www.openstreetmap.org/copyright) · [Scientific source credits](docs/SOURCE_ATTRIBUTION.md)

## Scientific results

The approved sample contains **289 Arsa listings** and 22 candidate predictors. The analysis used five buffered outer spatial folds. The selected LightGBM pipeline retained 19 predictors and a logarithmic target. Its pooled held-out result was **R² 0.173** and **RMSE 18,782.48 TL/m²**. The 30 m reference grid contained 1,682,738 eligible cells. The scenario index uses the valid study-area median as 100.

| Spatial model comparison | Held-out SHAP importance |
| --- | --- |
| ![Held-out performance comparison of RF, XGBoost, LightGBM and the median baseline](figures/model_comparison.png) | ![Grouped held-out SHAP importance for the selected LightGBM pipeline](figures/shap_oof_importance.png) |

The sample is 11 listings below the course minimum. Listing pins are provisional and spatial CV performance varies across folds. Maps describe explicitly defined parcel scenarios. SHAP explains the fitted model on the log scale.

## Architecture

```mermaid
flowchart LR
    A[Private authorized runtime archive] --> B[Local hash verification]
    B --> C[Raster windows and OSM geometries]
    B --> D[Approved LightGBM]
    C --> E[150 m weighted features and true-geometry distances]
    E --> D
    C --> F[Bounded Leaflet PNG tiles]
    D --> G[Valuation, scenario and exports]
    H[Standard Streamlit and Leaflet] <--> F
    H <--> G
```

Streamlit serves the application over one port. Leaflet requests display tiles through the component connection. Python renders those tiles from the approved local GeoTIFFs. Model inference and GIS extraction run locally in the application process. The optional OpenStreetMap basemap is off by default.

## Team

| Member | Student number |
| --- | --- |
| Mouad FADIL | 2210205570 |
| Mamadou Thiandoum | 2010205663 |
| Ezzaldeen SHARAHA | 2010205642 |
| Abdulmalek Alghazawi | 2010205529 |

[Assigned responsibilities](docs/TEAM_RESPONSIBILITIES.md)

## Live application

[Open Gölbaşı Land Intelligence on Streamlit Community Cloud](https://golbasi-land-intelligence.streamlit.app/). If Streamlit prompts for sign-in, use an authorized viewer account.

**Hosted scope.** The hosted Data and Model Management page shows the approved baseline and model information. The team will demonstrate private listing inspection, upload validation, model retraining, refreshed maps, and rollback to the professor using the authorized local application.

### Local reproduction

Run from the repository root with Python 3.14. Install the Debian libraries in [packages.txt](packages.txt) for Linux, and use the pinned dependencies.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
export GOLBASI_ASSET_ARCHIVE=/absolute/path/to/authorized-runtime.zip
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

An existing verified unpacked pack can be set through `GOLBASI_ASSETS`. On macOS, if OpenMP is unavailable, use the platform setup in the [reproduction guide](docs/REPRODUCIBILITY.md). The repository includes four runnable notebooks with reviewed aggregate or synthetic examples, and a live model check when authorized assets are supplied. Full scientific reruns require the protected research inputs. [Data access and licensing](docs/DATA_ACCESS.md) · [Scientific reproduction](docs/REPRODUCIBILITY.md)

## Zenodo DOI

The version DOI and its badge are pending an approved software release and verification. Repository source and aggregate evidence are prepared for review. The professor-only materials and runtime archive are maintained separately. [Citation metadata](CITATION.cff)

The MIT license covers the team’s original code. Third-party components, data, and research artifacts retain their separate terms. [Data and third-party attribution](docs/SOURCE_ATTRIBUTION.md)
