"""Independent GIS, support and arithmetic checks for the completed Stage 6 run."""
from contextlib import ExitStack, closing
from pathlib import Path
import sqlite3

from affine import Affine
import numpy as np
import pyogrio
import rasterio
import shapely as sh

from .extraction import PIXEL
from .valuation import FLAG_NODATA, NODATA, PARCEL, RESPONSE_BANDS, STATUS_BANDS, VALUE_BANDS
from ..modeling import predict_checked


def _mask_check(values, mask, label):
    if not np.array_equal(values == NODATA, ~mask) or not np.isfinite(values[mask]).all():
        raise ValueError(f"Unexpected NoData mask or nonfinite prediction: {label}")


def _match_raster(source, grid, nodata):
    assert source.crs.to_string() == grid["crs"]
    assert source.width == grid["width"] and source.height == grid["height"]
    assert source.transform == Affine(*grid["transform"])
    assert source.nodata == nodata and source.res == (PIXEL, PIXEL)


def _gis_check(path, transform, eligible, conservative, width, rasters, names):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        count, unique, kept = db.execute(
            "SELECT count(*), count(DISTINCT grid_row * ? + grid_col), sum(conservative) FROM valuation_cell_centres",
            (width,),
        ).fetchone()
        assert count == unique == eligible and kept == conservative
        table_crs = dict(db.execute("SELECT table_name, srs_id FROM gpkg_geometry_columns"))
        assert table_crs == {"valuation_cell_centres": 32636, "district_boundary": 32636}
    sample = pyogrio.read_dataframe(path, layer="valuation_cell_centres", max_features=48)
    r, c = sample.grid_row.to_numpy(), sample.grid_col.to_numpy()
    x = transform.c + (c + .5) * PIXEL
    y = transform.f - (r + .5) * PIXEL
    np.testing.assert_array_equal(x, sample.geometry.x.to_numpy())
    np.testing.assert_array_equal(y, sample.geometry.y.to_numpy())
    coords = list(zip(x, y))
    for src, name in zip(rasters, names):
        values = np.array(list(src.sample(coords, indexes=[1, 3, 5])), dtype="float32")
        np.testing.assert_array_equal(values, sample[[f"{name}_{suffix}" for suffix in
                                                      ("tl_m2", "scenario_idx", "baseline_idx")]].to_numpy())
    return {"eligible_unique_centres": count, "conservative_centres": kept, "raster_values_compared": len(sample)}


def _stats(values):
    q = np.quantile(values, [0, .05, .25, .5, .75, .95, 1])
    return {**dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"), q.tolist())),
            "positive": int((values > 0).sum()), "negative": int((values < 0).sum()), "zero": int((values == 0).sum())}


def validate(run: Path, extractor, pipeline, metadata):
    gis = run / "gis"
    cfg = metadata["configuration"]
    grid = metadata["grid"]
    names = [s["id"] for s in cfg["parcel_profiles"]]
    b, paired = map(names.index, (cfg["baseline"], cfg["matched_emsal"]))
    refs = [metadata["valid_valuation_stats"][name]["complete"]["median"] for name in names]
    fixed = refs[b]
    totals = dict.fromkeys(("district", "outside", "eligible", "low_coverage", "missing_predictor", "conservative",
                            "range_flag", "far_flag", "range_or_far_flag", "partial_raster_flag", "osm_edge_flag"), 0)
    inverse_checks = []
    with ExitStack() as stack:
        flags = stack.enter_context(rasterio.open(gis / "support_flags.tif"))
        qa = stack.enter_context(rasterio.open(gis / "coverage_diagnostics.tif"))
        prices = [stack.enter_context(rasterio.open(gis / f"{name}_valuation.tif")) for name in names]
        response = stack.enter_context(rasterio.open(gis / "matched_emsal_response.tif"))
        for src in (qa, *prices, response):
            _match_raster(src, grid, NODATA)
        _match_raster(flags, grid, FLAG_NODATA)
        assert flags.descriptions == STATUS_BANDS and response.descriptions == RESPONSE_BANDS
        assert all(p.descriptions == VALUE_BANDS for p in prices)
        for tile_index, (_, window) in enumerate(flags.block_windows(1)):
            status = flags.read(window=window)
            exclusion = status[1]
            district = status[0] == 1
            valid = exclusion == 1
            comp = status[7] == 1
            transform = flags.window_transform(window)
            x, y = np.meshgrid(transform.c + (np.arange(int(window.width)) + .5) * PIXEL,
                               transform.f - (np.arange(int(window.height)) + .5) * PIXEL)
            np.testing.assert_array_equal(district, sh.intersects_xy(extractor.boundary, x, y))
            assert np.all(status[0][~district] == 0) and np.all(exclusion[~district] == 0)
            assert np.all(status[2:][:, ~district] == FLAG_NODATA)
            assert np.isin(exclusion[district], [1, 2, 3]).all()
            assert np.isin(status[2:8][:, district], [0, 1]).all()
            np.testing.assert_array_equal(comp, valid & (status[2] != 1) & (status[3] != 1)
                                          & (status[4] != 1) & (status[6] != 1))
            np.testing.assert_array_equal(status[2][district] == 1, status[8][district] > 0)
            np.testing.assert_array_equal(exclusion == 2, (status[5] == 1) & (exclusion != 3))
            coverage, distance = qa.read([1, 2], window=window)
            assert np.all((coverage[district] >= 0) & (coverage[district] <= 1))
            assert np.all(coverage[~district] == NODATA) and np.all(distance[~district] == NODATA)
            assert np.all(coverage[valid] >= .95 - 1e-6) and np.all(coverage[comp] >= 1 - 1e-6)
            assert not np.any((status[3] == 1) & (distance < metadata["sample_distance_threshold_m"] - .001))
            assert not np.any(district & (status[3] == 0) & (distance > metadata["sample_distance_threshold_m"] + .001))

            payloads = [src.read(window=window) for src in prices]
            for payload, median, name in zip(payloads, refs, names):
                for i, layer in enumerate(payload):
                    _mask_check(layer, valid if i % 2 == 0 else comp, f"{name} band {i + 1}")
                assert np.all(payload[0][valid] > 0)
                np.testing.assert_array_equal(payload[1][comp], payload[0][comp])
                np.testing.assert_array_equal(payload[3][comp], payload[2][comp])
                np.testing.assert_array_equal(payload[5][comp], payload[4][comp])
                np.testing.assert_allclose(payload[2][valid], payload[0][valid] * 100 / median, rtol=1e-14)
                np.testing.assert_allclose(payload[4][valid], payload[0][valid] * 100 / fixed, rtol=1e-14)

            delta = response.read(window=window)
            for i, layer in enumerate(delta):
                _mask_check(layer, valid if i % 2 == 0 else comp, f"matched Emsal band {i + 1}")
            ref = payloads[b][0][valid]
            np.testing.assert_array_equal(delta[0][valid], payloads[paired][0][valid] - ref)
            np.testing.assert_allclose(delta[2][valid], delta[0][valid] * 100 / ref, rtol=1e-14)
            np.testing.assert_allclose(delta[4][valid], delta[0][valid] * 100 / fixed, rtol=1e-14)
            for j in (0, 2, 4):
                np.testing.assert_array_equal(delta[j + 1][comp], delta[j][comp])
            for key, mask in (
                ("district", district), ("outside", ~district), ("eligible", valid), ("low_coverage", exclusion == 2),
                ("missing_predictor", exclusion == 3), ("conservative", comp), ("range_flag", status[2] == 1),
                ("far_flag", status[3] == 1), ("range_or_far_flag", (status[2] == 1) | (status[3] == 1)),
                ("partial_raster_flag", status[4] == 1), ("osm_edge_flag", status[6] == 1),
            ):
                totals[key] += int(mask.sum())
            if tile_index % 3 == 0 and valid.any():
                sample = np.argwhere(valid)[valid.sum() // 2]
                i, j = sample
                inverse_checks.append((x[i, j], y[i, j], [p[0, i, j] for p in payloads]))
        assert totals["district"] == totals["eligible"] + totals["low_coverage"] + totals["missing_predictor"]
        assert totals["conservative"] > 0
        index_medians = {}
        for src, name in zip(prices, names):
            median = float(np.ma.median(src.read(3, masked=True)))
            assert abs(median - 100) < 1e-9
            index_medians[name] = {
                "complete_scenario_index": median,
                "conservative_scenario_index_same_denominator": float(np.ma.median(src.read(4, masked=True))),
                "fixed_baseline_index": float(np.ma.median(src.read(5, masked=True))),
            }
        response_stats = {name: _stats(response.read(i, masked=True).compressed())
                          for i, name in enumerate(RESPONSE_BANDS, 1)}
        gpkg = _gis_check(gis / "valuation_grid.gpkg", flags.transform, totals["eligible"],
                          totals["conservative"], flags.width, prices, names)

    exact = extractor.points([p[0] for p in inverse_checks], [p[1] for p in inverse_checks])
    expected = np.array([p[2] for p in inverse_checks])
    spatial = [name for name in pipeline.named_steps["schema"].numeric if name not in PARCEL]
    for i, scenario in enumerate(cfg["parcel_profiles"]):
        predicted = predict_checked(pipeline, exact[spatial].assign(**{name: scenario[name] for name in PARCEL}))
        np.testing.assert_allclose(predicted, expected[:, i], rtol=1e-12, atol=1e-9)
    return {"coverage_support_counts": totals, "index_medians": index_medians, "matched_response_stats": response_stats,
            "geopackage": gpkg, "recomputed_prediction_centres": len(inverse_checks), "grid_alignment_validated": True,
            "district_support_and_nodata_masks_validated": True}
