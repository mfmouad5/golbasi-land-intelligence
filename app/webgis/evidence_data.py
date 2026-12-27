"""Approved record projections, evidence summaries and local vector display."""
from functools import lru_cache
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely as sh

from .core import HANDOVER, STEP5, STEP6, WORK
from .cartography import ASSESSMENT_COLOURS, ASSESSMENT_NAMES, INDEX_COLOURS, INDEX_NAMES
from golbasi.geo.extraction import BANDS, LAYERS
from golbasi.spatial import sha256

SNAP=HANDOVER/"approved_snapshot"
PARCEL_FIELDS=("zoning","parcel_area_m2","emsal","gabari","title_status")
FLAGS={
    "conditional_duplicate_exclusion_pending":"Pending duplicate review",
    "location_discrepancy_over_1km":"Location difference >1 km",
    "shared_interest":"Shared interest",
    "estimated_zoning_attribute":"Estimated zoning input",
    "other_listing_attribute_source":"Other-listing attribute source",
    "log_unit_price_outlier":"Unit-price outlier",
    "date_order_conflict":"Date conflict",
    "osm_boundary_uncertain_any":"OSM query-edge warning",
}
FEATURES=(*PARCEL_FIELDS,*BANDS,*LAYERS.values())


@lru_cache(maxsize=1)
def model_tables():
    return (pd.read_csv(STEP5/"model_comparison_pooled.csv"),
            pd.read_csv(STEP5/"model_comparison_by_fold.csv"), pd.read_csv(STEP5/"shap_importance.csv"))


@lru_cache(maxsize=1)
def dictionary():
    rows=json.loads((WORK/"evidence/feature_dictionary.json").read_text())
    if set(rows)!=set(FEATURES):
        raise ValueError("Feature dictionary mismatch.")
    return rows


@lru_cache(maxsize=4)
def vector_layer(backend, layer):
    with backend.lock:
        geoms=backend.extractor.trees[layer].geometries
        # Simplification is only for browser context. The extraction tree stays intact.
        compact=sh.simplify(geoms, 95, preserve_topology=True)
    series=gpd.GeoSeries(compact,crs=32636).to_crs(4326)
    return json.loads(series.to_json(drop_id=True))
