"""Verified local point valuation and privacy-limited listing views."""
from dataclasses import dataclass
from functools import cached_property, lru_cache
import json
import math
import os
from pathlib import Path
from threading import RLock

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
import shapely as sh

from golbasi.geo.extraction import SpatialFeatures, LAYERS
from golbasi.geo.valuation import PARCEL, support_flags
from golbasi.modeling import predict_checked
from golbasi.spatial import sha256
from .assets import ROOT, verify_assets

STAGE = ROOT / "app"
WORK = ROOT
HANDOVER = Path(os.environ.get("GOLBASI_ASSETS", ROOT / "runtime-assets")).resolve()
STEP5 = ROOT / "evidence"
STEP6 = HANDOVER / "maps"
MODEL = HANDOVER / "model"
SCENARIOS = json.loads((ROOT / "configs/scenarios_approved.json").read_text())
LABELS = {
    "konut_1500_e015": "Baseline residential",
    "konut_1500_e020": "Matched Emsal residential",
    "konut_1000_e030": "Compact residential · limited direct support",
}
DISCLAIMER = "Model-based asking-price guidance. This is not an official appraisal."
TITLE = "A GIS and ML-Based Land Parcel Valuation System for Decision Support"


@dataclass(frozen=True)
class ModelVersion:
    name: str
    model: Path
    gis: Path
    metadata: dict

    def medians(self, reference):
        summaries = self.metadata["valid_valuation_stats"]
        return (summaries[reference]["complete"]["median"],
                summaries[SCENARIOS["baseline"]]["complete"]["median"])


def original_version():
    info = json.loads((STEP6 / "generation.json").read_text())
    info["label"] = "Approved Step 5 LightGBM · Step 6 maps"
    return ModelVersion("approved", MODEL / "final_pipeline.joblib", STEP6 / "gis", info)


@lru_cache(maxsize=5)
def verified_model(path: Path, expected: str):
    if sha256(path) != expected:
        raise ValueError("Model fingerprint failed.")
    return joblib.load(path)


def model_for(version):
    return verified_model(version.model, version.metadata["model"]["model_sha256"])


def fair_price(asking_total, area, predicted_unit, threshold_pct=15):
    if not all(math.isfinite(float(v)) and v > 0 for v in (asking_total, area, predicted_unit)):
        raise ValueError("Asking price, area and modeled price must be positive.")
    if not math.isfinite(threshold_pct) or not 0 <= threshold_pct <= 100:
        raise ValueError("Fair-price threshold must be between 0% and 100%.")
    unit = asking_total / area
    ratio = unit / predicted_unit
    limit = threshold_pct / 100
    below, above = 1 - limit, 1 + limit
    if ratio < below and not math.isclose(ratio, below, abs_tol=1e-12, rel_tol=0):
        status = "Underpriced relative to model"
    elif ratio > above and not math.isclose(ratio, above, abs_tol=1e-12, rel_tol=0):
        status = "Overpriced relative to model"
    else:
        status = "Within fair band"
    return {"asking_tl_m2": unit, "asking_total_tl": asking_total, "asking_to_model_ratio": ratio,
            "asking_difference_pct": 100 * (ratio - 1), "assessment": status, "threshold_pct": threshold_pct}


class Backend:
    def __init__(self):
        verify_assets(HANDOVER, os.environ.get("GOLBASI_ASSET_MANIFEST_SHA256"))
        self.base = original_version()
        self.schema = json.loads((MODEL / "prediction_schema.json").read_text())
        if sha256(MODEL / "prediction_schema.json") != self.base.metadata["model"]["schema_sha256"]:
            raise ValueError("Prediction schema fingerprint failed.")
        self.specs = {f["name"]: f for f in self.schema["inputs"]}
        self.spatial_specs = {name: f for name, f in self.specs.items() if name not in PARCEL}
        self.to_utm = Transformer.from_crs(4326, 32636, always_xy=True)
        self.to_geo = Transformer.from_crs(32636, 4326, always_xy=True)
        self.lock = RLock()

    @cached_property
    def district(self):
        file = HANDOVER / "approved_snapshot/inputs/golbasi_boundary.geojson"
        if sha256(file) != self.base.metadata["approved_input_sha256"][file.name]:
            raise ValueError("Boundary fingerprint failed.")
        geo = gpd.read_file(file).to_crs(4326).geometry.union_all()
        return geo

    @cached_property
    def extractor(self):
        return SpatialFeatures(HANDOVER).__enter__()

    def distance_flag(self, x, y):
        # Publish categorical grid support only; the underlying sampled sites stay private.
        with rasterio.open(self.base.gis / "support_flags.tif") as src:
            value = next(src.sample([(x, y)], indexes=4, masked=True))[0]
        return None if np.ma.is_masked(value) or value not in (0, 1) else bool(value)

    def coordinate(self, lon, lat):
        if not (math.isfinite(lon) and math.isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90):
            raise ValueError("Expected finite WGS84 longitude then latitude.")
        if not sh.intersects_xy(self.district, lon, lat):
            raise ValueError("The point lies outside the approved Gölbaşı boundary.")
        return self.to_utm.transform(lon, lat)

    @lru_cache(maxsize=128)
    def point(self, lon, lat):
        x, y = self.coordinate(lon, lat)
        with self.lock:
            result = self.extractor.points([x], [y]).iloc[0].to_dict()
        return {**result, "x":x, "y":y}

    def validate_parcel(self, parcel, strict_range=False):
        if set(parcel) != set(PARCEL):
            raise ValueError("Provide zoning, parcel area, Emsal, Gabari and title.")
        for col, value in parcel.items():
            spec = self.specs[col]
            if spec["type"] == "category" and value not in spec["training_levels"]:
                raise ValueError(f"{col} is not a category in the verified model schema.")
            if spec["type"] == "number":
                if not math.isfinite(value) or (value <= 0 if col == "parcel_area_m2" else value < 0):
                    raise ValueError(f"{col} must be a finite valid number.")
                if strict_range and not spec["training_min"] <= value <= spec["training_max"]:
                    raise ValueError(f"{col} is outside the accepted training range.")

    def estimate(self, lon, lat, parcel, reference, version=None, stop=None):
        version = version or self.base
        self.validate_parcel(parcel)
        row = self.point(lon, lat).copy()
        original_transit = row["dist_transport"]
        if stop is not None:
            sx, sy = self.coordinate(*stop)
            row["dist_transport"] = min(original_transit, math.hypot(row["x"]-sx, row["y"]-sy))
        chosen_flags = [f"osm_boundary_uncertain_{layer}" for layer, name in LAYERS.items()
                        if name in self.spatial_specs and layer != "centre_candidates"]
        row["osm_boundary_uncertain_any"] = any(
            row[name] for name in chosen_flags if not (name.endswith("public_transport") and
                                                       row["dist_transport"] <= row["osm_query_edge_distance_m"])
        )
        row["gee_min_valid_fraction"] = min(row[f"gee_valid_fraction_{name}"] for name in self.spatial_specs
                                             if f"gee_valid_fraction_{name}" in row)
        features = pd.DataFrame([{**row, **parcel}])
        numeric = {k: v for k, v in self.specs.items() if v["type"] == "number"}
        available = np.isfinite(features[list(numeric)]).all(axis=1).to_numpy()
        distant = self.distance_flag(row["x"], row["y"])
        flags = support_flags(features, numeric, .95, available, .5, np.array([distant is not False],dtype=float))
        out = {
            "longitude": lon, "latitude": lat, **parcel, "scenario_reference": reference,
            "model_version": version.name, "model_date_utc": version.metadata["model_date_utc"],
            "data_mode": "reference valuation",
            "raster_weighted_coverage": row["gee_min_valid_fraction"],
            "training_distance_status": "Unavailable" if distant is None else ("Outside benchmark" if distant else "Within benchmark"),
            "transport_m": row["dist_transport"], "original_transport_m": original_transit,
            **{k: v[0].item() for k, v in flags.items() if k != "district_center"},
        }
        out["out_of_range_predictors"] = ", ".join(col for col, spec in numeric.items()
            if not spec["training_min"]-2e-8 <= features[col].iat[0] <= spec["training_max"]+2e-8
            and np.isfinite(features[col].iat[0]))
        if out["valuation_status"] == 1:
            price = float(predict_checked(model_for(version), features[list(self.specs)])[0])
            med, fixed = version.medians(reference)
            out.update(predicted_tl_m2=price, predicted_total_tl=price*parcel["parcel_area_m2"],
                       scenario_reference_index=100*price/med, fixed_baseline_index=100*price/fixed)
        return out

def result_download(result, geojson=False):
    # Download only individual valuation fields from a curated service result.
    allowed = ("longitude", "latitude", *PARCEL, "scenario_reference", "model_version", "model_date_utc",
               "predicted_tl_m2", "predicted_total_tl", "scenario_reference_index", "fixed_baseline_index",
               "valuation_status", "raster_weighted_coverage", "predictor_outside_training_range",
               "far_from_training_site", "training_distance_status", "osm_selected_query_edge", "conservative_eligible",
               "raster_partial_coverage", "asking_tl_m2", "asking_total_tl", "assessment", "data_mode",
               "absolute_difference_tl_m2", "absolute_difference_total_tl")
    fields = {k: result[k] for k in allowed if k in result}
    if "model_version" in fields:
        fields["model_version"] = fields["model_version"].rsplit(".", 1)[-1]
    fields.update(unit_price_unit="TL/m²", total_price_unit="TL", interpretation="Model-based asking-price guidance")
    if not geojson:
        return pd.DataFrame([fields]).to_csv(index=False)
    lon, lat = fields.pop("longitude"), fields.pop("latitude")
    return json.dumps({"type":"FeatureCollection", "features":[{"type":"Feature",
                      "geometry":{"type":"Point","coordinates":[lon,lat]}, "properties":fields}]},
                      ensure_ascii=False, allow_nan=False)
