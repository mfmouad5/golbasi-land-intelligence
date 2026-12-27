"""Tiled valuation, support masks, district normalization and GIS exports."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely as sh
from rasterio.windows import Window
from scipy.spatial import cKDTree

from .extraction import BANDS, EPSG, PIXEL, QA_COLUMNS
from ..modeling import predict_checked

NODATA = -9999.0
FLAG_NODATA = 255
PARCEL = ("zoning", "parcel_area_m2", "emsal", "gabari", "title_status")
STATUS_BANDS = (
    "district_center", "valuation_status", "predictor_outside_training_range",
    "far_from_training_site", "raster_partial_coverage", "raster_below_95pct",
    "osm_selected_query_edge", "conservative_eligible", "outside_predictor_count",
)
VALUE_BANDS = (
    "asking_tl_m2_complete", "asking_tl_m2_conservative", "scenario_index_complete",
    "scenario_index_conservative", "fixed_baseline_index_complete", "fixed_baseline_index_conservative",
)
RESPONSE_BANDS = (
    "asking_delta_tl_m2_complete", "asking_delta_tl_m2_conservative",
    "asking_delta_pct_complete", "asking_delta_pct_conservative",
    "fixed_baseline_index_delta_complete", "fixed_baseline_index_delta_conservative",
)
EXTRA_DIAGNOSTICS = ("min_selected_raster_coverage", "nearest_training_site_distance_m", *QA_COLUMNS)


def support_flags(values, training, minimum_coverage, complete, threshold, distance):
    """One row per district centre; outside cells are handled by the writer."""
    coverage = values["gee_min_valid_fraction"].to_numpy()
    excluded = ~complete | (coverage < minimum_coverage)
    partial = coverage < 1 - 1e-10
    outside_count = np.zeros(len(values), dtype="uint8")
    for name, spec in training.items():
        x = values[name].to_numpy()
        outside_count += (x < spec["training_min"] - 2e-8) | (x > spec["training_max"] + 2e-8)
    far = distance > threshold
    osm = values.osm_boundary_uncertain_any.to_numpy()
    conservative = ~excluded & ~partial & (outside_count == 0) & ~far & ~osm
    # 0 outside, 1 eligible, 2 below weighted raster threshold, 3 missing predictor.
    status = np.where(~complete, 3, np.where(excluded, 2, 1))
    return {
        "district_center": np.ones(len(values), dtype=bool), "valuation_status": status,
        "predictor_outside_training_range": outside_count > 0, "far_from_training_site": far,
        "raster_partial_coverage": partial, "raster_below_95pct": coverage < minimum_coverage,
        "osm_selected_query_edge": osm, "conservative_eligible": conservative,
        "outside_predictor_count": outside_count,
    }


def raster_profile(extractor, window, count, dtype, nodata):
    return {
        "driver": "GTiff", "width": int(window.width), "height": int(window.height),
        "count": count, "dtype": dtype, "nodata": nodata, "crs": f"EPSG:{EPSG}",
        "transform": extractor.raster.window_transform(window), "tiled": True,
        "blockxsize": 256, "blockysize": 256, "compress": "deflate", "zlevel": 4,
        "predictor": 3 if "float" in dtype else 2, "BIGTIFF": "IF_SAFER",
    }


def open_writer(stack, path, extractor, extent, bands, dtype="float64", nodata=NODATA, units=None):
    writer = stack.enter_context(rasterio.open(
        path, "w", **raster_profile(extractor, extent, len(bands), dtype, nodata)
    ))
    writer.descriptions = bands
    if units:
        writer.units = units
    writer.update_tags(AREA_OR_POINT="Area",
                       SOFTWARE="CME434 Gölbaşı Step 6",
                       MODEL="LGBM_19_log", TARGET="asking price TL/m²")
    return writer


def local_window(tile, extent):
    return Window(tile.col_off - extent.col_off, tile.row_off - extent.row_off, tile.width, tile.height)


def first_pass(extractor, pipeline, schema, data, cfg, paths, scratch):
    """Solve spatial features once, then predict the three parcel profiles in each tile."""
    domains = {field["name"]: field for field in schema["inputs"] if field["name"] not in PARCEL}
    sites = np.unique(data[["x", "y"]].to_numpy(), axis=0)
    tree = cKDTree(sites)
    site_threshold = float(np.quantile(tree.query(sites, k=2)[0][:, 1], .95))
    scenarios = cfg["parcel_profiles"]
    minimum = cfg["common_rules"]["minimum_selected_raster_weighted_coverage"]
    extent = extractor.district_window()
    fraction_bands = tuple(f"gee_valid_fraction_{name}" for name in BANDS if name in domains)
    diag_bands = (*EXTRA_DIAGNOSTICS, *fraction_bands)
    eligible_total = 0
    with ExitStack() as stack:
        prices = open_writer(stack, scratch, extractor, extent, tuple(s["id"] for s in scenarios))
        flags = open_writer(stack, paths / "support_flags.tif", extractor, extent, STATUS_BANDS,
                            dtype="uint8", nodata=FLAG_NODATA)
        flags.update_tags(STATUS_LEGEND="0 outside district; 1 eligible; 2 coverage below 0.95; 3 missing predictor",
                          SITE_THRESHOLD_M=site_threshold, MIN_COVERAGE=minimum,
                          CONSERVATIVE="Eligible, full selected raster coverage, in range, near a sampled site, no OSM edge flag")
        qa = open_writer(stack, paths / "coverage_diagnostics.tif", extractor, extent, diag_bands,
                         dtype="float32", units=("fraction", "m", "granules", "observations",
                                                 *("fraction" for _ in fraction_bands)))
        for i, tile in enumerate(extractor.tiles(), 1):
            x, y = extractor.centers(tile)
            inside = sh.intersects_xy(extractor.boundary, x, y)
            window = local_window(tile, extent)
            val_out = np.full((len(scenarios), *inside.shape), NODATA)
            flag_out = np.full((len(STATUS_BANDS), *inside.shape), FLAG_NODATA, dtype="uint8")
            flag_out[:2] = 0
            qa_out = np.full((len(diag_bands), *inside.shape), NODATA, dtype="float32")
            if inside.any():
                feature = extractor.grid_tile(tile, inside, tuple(domains))
                distance = tree.query(np.column_stack((x[inside], y[inside])))[0]
                feature["nearest_training_site_distance_m"] = distance
                feature["min_selected_raster_coverage"] = feature["gee_min_valid_fraction"]
                complete = np.isfinite(feature[list(domains)]).all(axis=1).to_numpy()
                flags_for_rows = support_flags(feature, domains, minimum, complete, site_threshold, distance)
                for band, name in enumerate(STATUS_BANDS):
                    flag_out[band, inside] = flags_for_rows[name]
                for band, name in enumerate(diag_bands):
                    qa_out[band, inside] = np.where(np.isfinite(feature[name]), feature[name], NODATA)
                eligible = flags_for_rows["valuation_status"] == 1
                eligible_total += int(eligible.sum())
                if eligible.any():
                    spatial = feature.loc[eligible, list(domains)]
                    for band, scenario in enumerate(scenarios):
                        X = spatial.assign(**{name: scenario[name] for name in PARCEL})
                        predicted = predict_checked(pipeline, X)
                        if not np.all(predicted > 0.0):
                            raise ValueError(f"Nonpositive asking-price prediction: {scenario['id']}")
                        values = np.full(len(feature), NODATA)
                        values[eligible] = predicted
                        val_out[band, inside] = values
            prices.write(val_out, window=window)
            flags.write(flag_out, window=window)
            qa.write(qa_out, window=window)
            if i % 12 == 0:
                print(f"Extracted {i} tiles; {eligible_total:,} eligible centres so far.", flush=True)
    return site_threshold


def indexed(values, base):
    return np.where(values != NODATA, values * (100 / base), NODATA)


def mask_to(values, valid):
    return np.where(valid, values, NODATA)


def scenario_stats(scratch, flags_path, scenarios):
    with rasterio.open(scratch) as prices, rasterio.open(flags_path) as flags:
        eligible = flags.read(2) == 1
        conservative = flags.read(8) == 1
        summary = {}
        for i, scenario in enumerate(scenarios, 1):
            v = prices.read(i)
            parts = {}
            for key, mask in (("complete", eligible), ("conservative", conservative)):
                q = np.quantile(v[mask], [0, .05, .5, .95, 1])
                parts[key] = dict(zip(("min", "p05", "median", "p95", "max"), q.tolist()))
            summary[scenario["id"]] = parts
    return summary


def grid_geopackage_block(gpkg, transform, window, status, qa, priced, response, profile_ids):
    selected = status[1] == 1
    row, col = np.nonzero(selected)
    if not len(row):
        return
    row += int(window.row_off)
    col += int(window.col_off)
    columns = {
        "grid_row": row.astype("int32"), "grid_col": col.astype("int32"),
        "raster_coverage": qa[0][selected], "nearest_site_m": qa[1][selected],
        "range_flag": status[2][selected], "far_flag": status[3][selected],
        "partial_raster_flag": status[4][selected], "osm_edge_flag": status[6][selected],
        "conservative": status[7][selected], "range_count": status[8][selected],
        "emsal_delta_tl_m2": response[0][selected].astype("float32"),
        "emsal_delta_pct": response[2][selected].astype("float32"),
        "emsal_delta_baseline_idx": response[4][selected].astype("float32"),
    }
    for scenario_id, values in zip(profile_ids, priced):
        for key, index in (("tl_m2", 0), ("scenario_idx", 2), ("baseline_idx", 4)):
            columns[f"{scenario_id}_{key}"] = values[index][selected].astype("float32")
    gdf = gpd.GeoDataFrame(columns, geometry=gpd.points_from_xy(
        transform.c + (col + .5) * PIXEL, transform.f - (row + .5) * PIXEL), crs=EPSG)
    pyogrio.write_dataframe(gdf, gpkg, layer="valuation_cell_centres", driver="GPKG", append=gpkg.exists(),
                            layer_options={"SPATIAL_INDEX": "YES"})


def second_pass(extractor, cfg, paths, scratch, summary):
    """Normalize using whole-district medians, then stream final rasters and GIS rows."""
    extent = extractor.district_window()
    scenarios = cfg["parcel_profiles"]
    ids = [s["id"] for s in scenarios]
    b = ids.index(cfg["baseline"])
    paired = ids.index(cfg["matched_emsal"])
    median = [summary[key]["complete"]["median"] for key in ids]
    fixed = median[b]
    gpkg = paths / "valuation_grid.gpkg"
    with ExitStack() as stack:
        prices = stack.enter_context(rasterio.open(scratch))
        flags = stack.enter_context(rasterio.open(paths / "support_flags.tif"))
        qa = stack.enter_context(rasterio.open(paths / "coverage_diagnostics.tif"))
        outputs = []
        for scenario, m in zip(scenarios, median):
            writer = open_writer(stack, paths / f"{scenario['id']}_valuation.tif", extractor, extent, VALUE_BANDS,
                                 units=("TL/m²", "TL/m²", "index", "index", "index", "index"))
            writer.update_tags(SCENARIO=str(scenario), SCENARIO_MEDIAN_TL_M2=m, BASELINE_MEDIAN_TL_M2=fixed,
                               CONSERVATIVE_INDEX_RULE="Same district denominator, limited support masked")
            outputs.append(writer)
        response = open_writer(stack, paths / "matched_emsal_response.tif", extractor, extent, RESPONSE_BANDS,
                               units=("TL/m²", "TL/m²", "%", "%", "index points", "index points"))
        response.update_tags(MATCHED=ids[paired], BASELINE=ids[b], BASELINE_MEDIAN_TL_M2=fixed,
                             INTERPRETATION="Model response to matched Emsal inputs; no causal inference")
        for i, (_, window) in enumerate(prices.block_windows(1), 1):
            raw = prices.read(window=window)
            status = flags.read(window=window)
            q = qa.read([1, 2], window=window)
            valid = status[1] == 1
            conservative = status[7] == 1
            priced = []
            for band, writer in enumerate(outputs):
                v = raw[band]
                scenario_index = indexed(v, median[band])
                baseline_index = indexed(v, fixed)
                payload = np.stack((v, mask_to(v, conservative), scenario_index, mask_to(scenario_index, conservative),
                                    baseline_index, mask_to(baseline_index, conservative)))
                writer.write(payload, window=window)
                priced.append(payload)
            delta = mask_to(raw[paired] - raw[b], valid)
            percent = np.full(delta.shape, NODATA)
            percent[valid] = 100 * delta[valid] / raw[b][valid]
            idx_delta = mask_to(delta * 100 / fixed, valid)
            differences = np.stack((delta, mask_to(delta, conservative), percent, mask_to(percent, conservative),
                                    idx_delta, mask_to(idx_delta, conservative)))
            response.write(differences, window=window)
            grid_geopackage_block(gpkg, prices.transform, window, status, q, priced, differences, ids)
            if i % 18 == 0:
                print(f"Exported {i} raster blocks and corresponding GIS cells.", flush=True)
    district = gpd.GeoDataFrame({"district": ["Gölbaşı"], "grid_crs": [f"EPSG:{EPSG}"]},
                                geometry=[extractor.boundary], crs=EPSG)
    pyogrio.write_dataframe(district, gpkg, layer="district_boundary", driver="GPKG")


def generate(extractor, pipeline, schema, data, cfg, paths: Path):
    durations = {}
    with TemporaryDirectory(prefix=".stage6-tmp-", dir=paths) as temp:
        scratch = Path(temp) / "prices.tif"
        start = perf_counter()
        distance = first_pass(extractor, pipeline, schema, data, cfg, paths, scratch)
        durations["tiled_extraction_prediction_s"] = perf_counter() - start
        start = perf_counter()
        summary = scenario_stats(scratch, paths / "support_flags.tif", cfg["parcel_profiles"])
        second_pass(extractor, cfg, paths, scratch, summary)
        durations["normalize_and_export_s"] = perf_counter() - start
    return summary, distance, durations
