# GIS and valuation processing

The authorized workflow uses a matched approved snapshot and manifest. Keep all inputs read-only. For each point, intersect a 150 m circle with native working-grid cell footprints. For each band, divide the valid weighted sum by valid intersection area. Coverage is valid intersection area divided by total buffer area. Areas within boundary cells contribute fractionally. Source raster grids and QA rasters must agree in CRS, transform and band order. Hold separate masks for absent data, coverage, predictor range, sampled-site distance and OSM query edge.

Use the frozen GEE export scripts in the authorized snapshot to reproduce the dated imagery and covariate exports. Preserve their documented cloud masks, imagery periods, native-resolution aggregation, exact 30 m EPSG:32636 transform, band order and QA outputs. The sources and periods are given in the [feature dictionary](../evidence/feature_dictionary.json) and [attribution](SOURCE_ATTRIBUTION.md). An Earth Engine account is used only for controlled upstream exports. Frozen export hashes are required for exact reproduction. The application always reads local assets.

For accessibility, use the approved extracted OSM geometries and a 10 km source search buffer. Distances are projected metric point-to-geometry distances via a spatial index. A nearest object beyond the extraction boundary distance is uncertain. Simplified browser shapes are visualization only. Train on the canonical regression CSV and approved fold roles following the authorized workflow.

For mapping, use a tiled 30 m grid aligned to the GEE raster. Retain cells whose centers fall in the approved boundary. Leave estimates absent if any selected weighted raster coverage is below 95%. A stricter display also masks incomplete coverage and range, sampled-site and query-edge flags. The 1,484.388 m rule is the observed 95th percentile of leave-one-site-out nearest-other-site separation and is a support heuristic. Save scenario indexes as 100 times the estimate divided by the complete district median for that scenario. Divide by the fixed baseline median for cross-scenario comparisons.

## Predictor data dictionary

| Name | Measurement and source | Native scale or type |
|---|---|---|
| `zoning` | Advertised planning category | Category |
| `emsal` | Advertised Kaks/floor-area ratio | Ratio |
| `gabari` | Advertised height restriction, including Serbest | Category |
| `parcel_area_m2` | Advertised land area | m² |
| `title_status` | Advertised title classification | Category |
| `ndvi` | Sentinel-2 Jun–Sep 2026, (B8−B4)/(B8+B4) | 10 m, unitless |
| `ndbi` | Sentinel-2 Jun–Sep 2026, (B11−B8)/(B11+B8) | 20 m limiting band, unitless |
| `mndwi` | Sentinel-2 Jun–Sep 2026, (B3−B11)/(B3+B11) | 20 m limiting band, unitless |
| `ntl` | NOAA/EOG VIIRS monthly 2025 clear-observation weighted average radiance | ≈464 m, nW/cm²/sr |
| `elevation` | SRTM GL1 2000 | Nominal 30 m, m |
| `slope` | Native SRTM DEM slope | Nominal 30 m, degrees |
| `builtup_share` | ESA WorldCover v200 2021 class 50 share | 10 m input, fraction |
| `tree_share` | ESA WorldCover v200 2021 class 10 share | 10 m input, fraction |
| `crop_share` | ESA WorldCover v200 2021 class 40 share | 10 m input, fraction |
| `builtup_change` | JRC GHSL P2023A 2020 minus 2000 built surface | m² per native 100 m cell, excluded from chosen model |
| `dist_main_road` | Closest main-road geometry in approved OSM 21 Dec 2026 extract | Vector, metres |
| `dist_transport` | Closest eligible transport geometry, approved OSM extract, proposed rail removed | Vector, metres |
| `dist_school` | Closest education feature, approved OSM extract | Vector, metres |
| `dist_hospital` | Closest hospital feature, approved OSM extract | Vector, metres, excluded from chosen model |
| `dist_park` | Closest park feature, approved OSM extract | Vector, metres, excluded from chosen model |
| `dist_water` | Closest selected water geometry, approved OSM extract | Vector, metres |
| `dist_centre` | Approved Gölbaşı centre geometry, approved OSM extract | Vector, metres |
| `unit_tl_m2` | Advertised total asking price divided by advertised area | TL/m² target, log during selected-model fit |

The row-level 151-field dictionary and study data remain in the authorized handover. [Predictor metadata used by the staged UI](../evidence/feature_dictionary.json)
