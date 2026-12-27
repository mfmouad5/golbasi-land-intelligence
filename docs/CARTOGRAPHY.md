# Cartographic design and classification

The interface uses a navy/teal/slate visual system; map colours encode separate scientific quantities.
Raster drawing uses bounded 256-pixel PNG windows, nearest-neighbour reprojected from the verified
30 m layers. NoData stays transparent. The display does not alter scientific raster values.

| Layer | Classification |
|---|---|
| Asking TL/m² | Continuous piecewise-linear RGB ramp through #12584F, #72B88A, #F5ECA4, #EA903D and #9B2234. Shared endpoints are the minimum approved scenario p05 and maximum approved scenario p95 (about 1,690 to 16,218 TL/m²); outside values use the end colours. Numeric legend marks are computed from the same endpoints. |
| Scenario and fixed-baseline index | <80 #2166AC. 80 to <95 #67A9CF. 95 to 105 inclusive #E6F598. >105 to 125 inclusive #FDAE61. >125 #B2182B. |
| Support overlay | Green retained, amber range/distance/coverage/OSM warning, red unavailable. This is an applicability diagnostic. |

Predictor raster views show raw source pixels at display resolution. A point query computes the same 150 m fractional-area mean and true-geometry distances used in Step 5. The public application obtains only categorical sampled-site support from the corresponding 30 m grid cell.

Optional OpenStreetMap Carto tiles are served by the provider directly to the browser only when a user
selects them. No bulk download, caching override, proxy or offline storage is used. Provider policy and
source attribution remain applicable. Offline use relies on the approved locally stored rasters and vectors.
https://operations.osmfoundation.org/policies/tiles/
