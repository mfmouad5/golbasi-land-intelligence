"""Verify inputs, model and extraction; scan the grid without valuation predictions."""
import argparse
import os
import json
import platform
import resource
from pathlib import Path
from time import perf_counter

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import shapely as sh
from rasterio.transform import rowcol
from rasterio.windows import Window
from scipy.spatial import cKDTree
from sklearn.compose import TransformedTargetRegressor

from golbasi.geo.extraction import BANDS, EPSG, PIXEL, SpatialFeatures
from golbasi.modeling import columns_for, predict_checked
from golbasi.spatial import load_checkpoint, sha256

WORK = Path(os.environ["GOLBASI_SCIENTIFIC_WORK"]).resolve() if "GOLBASI_SCIENTIFIC_WORK" in os.environ else Path(__file__).resolve().parents[1]
HANDOVER = WORK.parent
RUN = WORK / "stage5/step5-run-01"
PARCEL = ["zoning", "parcel_area_m2", "emsal", "gabari", "title_status"]


def verify_step5(data, policy, source):
    fingerprints = json.loads((WORK / "reproducibility/original_run_hashes.json").read_text())
    actual = {p.relative_to(RUN).as_posix(): sha256(p) for p in RUN.rglob("*") if p.is_file()}
    if actual != fingerprints:
        raise ValueError("Original Step 5 artifacts changed.")
    metadata = json.loads((RUN / "model_metadata.json").read_text())
    schema = json.loads((RUN / "prediction_schema.json").read_text())
    predictor_columns = [field["name"] for field in schema["inputs"]]
    target = {"name": "unit_tl_m2", "unit": "TL/m²", "kind": "asking price", "transform": "log", "inverse": "exp"}
    if (metadata["source_sha256"] != source or metadata["selected_arm"] != "LGBM_19_log"
            or predictor_columns != metadata["selected_predictors"] or predictor_columns != columns_for(policy, "19")
            or schema["target"] != target or actual["final_pipeline.joblib"] != metadata["reload"]["pipeline_sha256"]):
        raise ValueError("Step 5 model lineage or prediction schema mismatch.")
    pipe = joblib.load(RUN / "final_pipeline.joblib")
    model = pipe.named_steps["predictor"]
    if (not isinstance(model, TransformedTargetRegressor) or model.func is not np.log
            or model.inverse_func is not np.exp or model.regressor_.__class__.__name__ != "LGBMRegressor"):
        raise ValueError("Unexpected model or target transform.")
    X = data[predictor_columns]
    predicted = predict_checked(pipe, X)
    internal = model.regressor_.predict(pipe[:-1].transform(X))
    saved = pd.read_csv(RUN / "reload_reference_PRIVATE.csv", float_precision="round_trip")
    np.testing.assert_array_equal(data.point_id, saved.point_id)
    np.testing.assert_array_equal(predicted, saved.prediction_tl_m2)
    np.testing.assert_array_equal(predicted, np.exp(internal))
    return pipe, schema, {
        "verified_original_artifacts": len(actual), "model_sha256": actual["final_pipeline.joblib"],
        "schema_sha256": actual["prediction_schema.json"], "model": metadata["selected_arm"],
        "inverse": "exp", "bitwise_reference_match_rows": len(X),
    }


def compare(original, current, test_name):
    rows = []
    for name in current:
        if name.startswith("osm_boundary_uncertain"):
            expected = original[name].astype(str).str.lower().map({"true": True, "false": False})
            np.testing.assert_array_equal(current[name], expected)
            error = 0.0
        else:
            np.testing.assert_allclose(current[name], pd.to_numeric(original[name]), atol=2e-8, rtol=1e-11)
            error = float(np.nanmax(np.abs(current[name] - pd.to_numeric(original[name]))))
        rows.append({"test": test_name, "field": name, "rows": len(current), "max_absolute_error": error})
    return rows


def parity_checks(extractor, data, pipe, schema):
    points = gpd.read_file(HANDOVER / "approved_snapshot/inputs/value_points.geojson").to_crs(EPSG)
    points = points.set_index("point_id").loc[data.point_id]
    x, y = points.geometry.x.to_numpy(), points.geometry.y.to_numpy()
    # Stage 4 stores coordinates rounded to millimetres. Stage 3 used the
    # original projected geometry for fractional overlap and OSM distances.
    np.testing.assert_allclose(x, data.x, rtol=0, atol=0.00051)
    np.testing.assert_allclose(y, data.y, rtol=0, atol=0.00051)
    reconstructed = extractor.points(x, y)
    checks = compare(data, reconstructed, "approved_training_points")
    spatial = [item["name"] for item in schema["inputs"] if item["name"] not in PARCEL]
    np.testing.assert_array_equal(
        predict_checked(pipe, data[PARCEL].join(reconstructed[spatial])),
        predict_checked(pipe, data),
    )

    # Nearest raster centers to the approved points span the observed study area.
    row, col = rowcol(extractor.raster.transform, x, y)
    centers = sorted(set(zip(row, col)))
    selected = [centers[i] for i in np.linspace(0, len(centers) - 1, 72, dtype=int)]
    pairs = []
    for r, c in selected:
        tile = Window(c - 2, r - 2, 5, 5)
        xs, ys = extractor.centers(tile)
        if not sh.intersects_xy(extractor.boundary, xs[2, 2], ys[2, 2]):
            continue
        mask = np.zeros((5, 5), dtype=bool)
        mask[2, 2] = True
        pairs.append((xs[2, 2], ys[2, 2], extractor.grid_tile(tile, mask, spatial)))
    grid = pd.concat([p[2] for p in pairs], ignore_index=True)
    point = extractor.points([p[0] for p in pairs], [p[1] for p in pairs])
    selected_flags = [name for name in grid if name.startswith("osm_boundary_uncertain_") and not name.endswith("_any")]
    point["osm_boundary_uncertain_any"] = point[selected_flags].any(axis=1)
    point["gee_min_valid_fraction"] = point[[f"gee_valid_fraction_{name}" for name in spatial if name in BANDS]].min(axis=1)
    checks.extend(compare(point, grid, "grid_kernel_vs_exact_point"))
    return checks


def scan_grid(extractor, data, schema):
    """Count availability and support by tile, with no grid model inference."""
    numeric = {item["name"]: item for item in schema["inputs"] if item["name"] not in PARCEL}
    unique_sites = np.unique(data[["x", "y"]].to_numpy(), axis=0)
    tree = cKDTree(unique_sites)
    train_nn = tree.query(unique_sites, k=2)[0][:, 1]
    threshold = float(np.quantile(train_nn, 0.95))
    counts = dict.fromkeys(["district_centers", "coverage_100pct", "coverage_at_least_95pct",
                             "coverage_at_least_80pct", "any_selected_input_nodata",
                             "selected_osm_query_edge", "numeric_outside_training_range",
                             "far_from_training_site", "joint_range_or_distance_flag"], 0)
    by_feature = dict.fromkeys(numeric, 0)
    started = perf_counter()
    tile_count = 0
    loss_sample = []
    for tile in extractor.tiles():
        x, y = extractor.centers(tile)
        inside = sh.intersects_xy(extractor.boundary, x, y)
        size = int(inside.sum())
        if not size:
            continue
        tile_count += 1
        frame = extractor.grid_tile(tile, inside, tuple(numeric))
        minimum = frame.gee_min_valid_fraction.to_numpy()
        complete = np.isfinite(frame[list(numeric)]).all(axis=1).to_numpy()
        far = tree.query(np.column_stack([x[inside], y[inside]]))[0] > threshold
        outside = np.zeros(size, dtype=bool)
        for name, limits in numeric.items():
            lo, hi = limits["training_min"], limits["training_max"]
            v = frame[name].to_numpy()
            # Source CSV precision is nanounits; avoid floating point flags right on support bounds.
            flagged = (v < lo - 2e-8) | (v > hi + 2e-8)
            outside |= flagged
            by_feature[name] += int(flagged.sum())
        for key, value in (
            ("district_centers", size), ("coverage_100pct", np.sum(complete & (minimum >= 1 - 1e-10))),
            ("coverage_at_least_95pct", np.sum(complete & (minimum >= .95))),
            ("coverage_at_least_80pct", np.sum(complete & (minimum >= .80))),
            ("any_selected_input_nodata", np.sum(~complete)),
            ("selected_osm_query_edge", frame.osm_boundary_uncertain_any.sum()),
            ("numeric_outside_training_range", outside.sum()), ("far_from_training_site", far.sum()),
            ("joint_range_or_distance_flag", (outside | far).sum()),
        ):
            counts[key] += int(value)
        if len(loss_sample) < 24:
            partial = np.flatnonzero(minimum < 1 - 1e-10)[:24 - len(loss_sample)]
            for i in partial:
                loss_sample.append((x[inside][i], y[inside][i], frame.iloc[i].to_dict()))
    if loss_sample:
        spatial = tuple(numeric)
        check = pd.DataFrame([p[2] for p in loss_sample])
        exact = extractor.points([p[0] for p in loss_sample], [p[1] for p in loss_sample])
        fractions = [f"gee_valid_fraction_{name}" for name in spatial if name in BANDS]
        qa = ["gee_qa_s2_mean_valid_granules", "gee_qa_viirs_mean_clear_observations"]
        np.testing.assert_allclose(check[list(spatial) + fractions + qa],
                                   exact[list(spatial) + fractions + qa], atol=2e-8, rtol=1e-11)
    w = extractor.district_window()
    t = extractor.raster.window_transform(w)
    return {
        "window_col_row_width_height": list(w.flatten()), "transform": list(t)[:6],
        "crs": f"EPSG:{EPSG}", "pixel_m": PIXEL, "boundary_area_km2": extractor.boundary.area / 1e6,
        "envelope_cells": int(w.width * w.height), "nonempty_tiles": tile_count, "tile_size": 256,
        "counts": counts, "outside_by_feature": by_feature, "unique_training_sites": len(unique_sites),
        "training_site_nn_p95_m": threshold, "partial_coverage_grid_centers_cross_checked": len(loss_sample),
        "scan_wall_seconds": perf_counter() - started,
    }


def parcel_summary(data, dest):
    counts = data.groupby(PARCEL, dropna=False).size().rename("exact_count").reset_index()
    counts.sort_values("exact_count", ascending=False).to_csv(dest / "observed_parcel_profiles_PRIVATE.csv", index=False)
    for name in ("zoning", "gabari", "title_status"):
        data[name].value_counts().to_csv(dest / f"{name}_counts.csv", header=["count"])
    data[["parcel_area_m2", "emsal"]].describe(percentiles=[.1, .25, .5, .75, .9]).to_csv(
        dest / "parcel_numeric_summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dest = args.output.resolve()
    if not dest.is_relative_to(WORK / "stage6"):
        raise ValueError("Write only to the private Stage 6 working directory.")
    dest.mkdir(parents=True)
    data, policy, _, _, source = load_checkpoint(HANDOVER)
    pipe, schema, validation = verify_step5(data, policy, source)
    parcel_summary(data, dest)
    with SpatialFeatures(HANDOVER) as extractor:
        print("Verified saved model and local raster/vector assets.", flush=True)
        checks = parity_checks(extractor, data, pipe, schema)
        pd.DataFrame(checks).to_csv(dest / "extraction_parity.csv", index=False)
        print("Training-point and grid-center parity passed; scanning tiles for coverage and support.", flush=True)
        grid = scan_grid(extractor, data, schema)
        raster = extractor.raster
        assets = {"hashes": extractor.hashes, "boundary_source_crs": extractor.boundary_source_crs,
                  "boundary_projected_bounds": extractor.boundary.bounds, "osm_counts": extractor.layer_counts,
                  "raster_shape": raster.shape, "raster_transform": list(raster.transform)[:6],
                  "raster_bounds": list(raster.bounds), "raster_nodata": raster.nodata,
                  "feature_bands": raster.descriptions, "qa_bands": extractor.qa.descriptions}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {"model": validation, "assets": assets, "grid": grid,
              "peak_process_rss_mib": rss / (2**20 if platform.system() == "Darwin" else 1024),
              "maximum_training_feature_absolute_error": max(row["max_absolute_error"] for row in checks
                                                               if row["test"] == "approved_training_points"),
              "grid_parity_rows": next(row["rows"] for row in checks if row["test"] == "grid_kernel_vs_exact_point")}
    (dest / "readiness.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
