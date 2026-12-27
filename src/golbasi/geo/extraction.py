"""Offline Stage 6/7 feature extraction for projected EPSG:32636 points."""
import json
import math
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely as sh
from rasterio.windows import Window, from_bounds
from scipy.ndimage import correlate

from ..spatial import sha256

EPSG = 32636
PIXEL = 30
RADIUS = 150
QUAD_SEGS = 64
HALO = RADIUS // PIXEL
BANDS = ("ndvi", "ndbi", "mndwi", "ntl", "elevation", "slope", "builtup_share",
         "tree_share", "crop_share", "builtup_change")
QA_BANDS = ("s2_min_valid_granules", "viirs_clear_observations")
QA_COLUMNS = ("gee_qa_s2_mean_valid_granules", "gee_qa_viirs_mean_clear_observations")
LAYERS = {
    "main_roads": "dist_main_road", "public_transport": "dist_transport", "schools": "dist_school",
    "hospitals": "dist_hospital", "parks": "dist_park", "water": "dist_water",
    "centre_candidates": "dist_centre",
}
INPUT_NAMES = ("Golbasi_gee_features_30m.tif", "Golbasi_gee_coverage_QA_30m.tif",
               "golbasi_boundary.geojson", "Golbasi_OSM_Layers.zip")


def approved_inputs(handover):
    root = handover / "approved_snapshot/inputs"
    manifest = json.loads((handover / "INPUT_MANIFEST.json").read_text())
    expected = {item["path"]: item["sha256"] for item in manifest["bundled_files"]}
    expected.update({f"approved_snapshot/inputs/{item['filename']}": item["sha256"]
                     for item in manifest["external_rasters"]})
    inputs = {name: root / name for name in INPUT_NAMES}
    hashes = {name: sha256(path) for name, path in inputs.items()}
    if any(expected[f"approved_snapshot/inputs/{name}"] != digest for name, digest in hashes.items()):
        raise ValueError("Stage 6 source digest differs from the approved manifest.")
    return inputs, hashes


def load_osm(archive, boundary):
    trees, counts = {}, {}
    with ZipFile(archive) as osm, TemporaryDirectory(prefix="golbasi-osm-") as tmp:
        manifest = json.loads(osm.read("osm_layers/manifest.json"))
        if manifest["crs"] != f"EPSG:{EPSG}" or manifest["buffer_m"] != 10000 or set(manifest["layers"]) != set(LAYERS):
            raise ValueError("Unexpected OSM layer manifest.")
        for name in LAYERS:
            desc = manifest["layers"][name]
            path = Path(tmp) / f"{name}.gpkg"
            if desc["file"] != path.name or desc["status"] != "downloaded":
                raise ValueError(f"Unexpected OSM member: {name}")
            path.write_bytes(osm.read(f"osm_layers/{path.name}"))
            layer = gpd.read_file(path)
            if (layer.crs is None or layer.crs.to_epsg() != EPSG or len(layer) != desc["count"]
                    or layer.duplicated(["element", "id"]).any() or not layer.geometry.is_valid.all()
                    or layer.geometry.is_empty.any()):
                raise ValueError(f"Invalid approved OSM geometry or metadata: {name}")
            if name == "public_transport":
                layer = layer[layer.railway != "proposed"]
                if len(layer) != 2680:
                    raise ValueError("Unexpected active transport feature count.")
            if name == "centre_candidates":
                layer = layer[(layer.element == "node") & (layer.id.astype(str) == "270059039")
                              & (layer.name == "Gölbaşı")]
                if len(layer) != 1 or not layer.geometry.within(boundary).all():
                    raise ValueError("Approved town centre could not be identified.")
            counts[name] = {"source": desc["count"], "used": len(layer)}
            trees[name] = sh.STRtree(layer.geometry.to_numpy())
    return trees, counts, boundary.buffer(manifest["buffer_m"]).boundary


def fractional_weights(x, y, left, top):
    buffer = sh.Point(x, y).buffer(RADIUS, quad_segs=QUAD_SEGS)
    return sh.area(sh.intersection(sh.box(left, top - PIXEL, left + PIXEL, top), buffer))


def centered_kernel():
    row, col = np.mgrid[-HALO:HALO + 1, -HALO:HALO + 1]
    return fractional_weights(0, 0, PIXEL * (col - 0.5), PIXEL * (0.5 - row))


def reduce_point(stack, weights):
    valid = ~np.ma.getmaskarray(stack) & np.isfinite(stack.data)
    valid_area = np.sum(valid * weights, axis=(1, 2))
    numerator = np.sum(np.where(valid, stack.data, 0) * weights, axis=(1, 2))
    return (np.divide(numerator, valid_area, out=np.full(len(stack), np.nan), where=valid_area > 0),
            np.clip(valid_area / weights.sum(), 0, 1))


class SpatialFeatures:
    """Use as a context manager. Inputs and results use UTM 36N metres."""

    def __init__(self, handover):
        paths, self.hashes = approved_inputs(handover)
        self.paths = paths
        district = gpd.read_file(paths[INPUT_NAMES[2]])
        if district.crs is None or district.empty:
            raise ValueError("Approved boundary has no defined CRS or geometry.")
        self.boundary_source_crs = district.crs.to_string()
        self.boundary = district.to_crs(EPSG).geometry.union_all()
        if self.boundary.geom_type not in ("Polygon", "MultiPolygon") or not self.boundary.is_valid:
            raise ValueError("District boundary is not a valid polygon.")
        sh.prepare(self.boundary)
        self.trees, self.layer_counts, self.query_edge = load_osm(paths[INPUT_NAMES[3]], self.boundary)
        self.kernel = centered_kernel()

    def __enter__(self):
        self._stack = ExitStack()
        try:
            self.raster, self.qa = [self._stack.enter_context(rasterio.open(self.paths[name]))
                                    for name in INPUT_NAMES[:2]]
            r, q = self.raster, self.qa
            aligned = (r.crs is not None and r.crs.to_epsg() == EPSG and q.crs == r.crs
                       and r.transform == q.transform and r.shape == q.shape and r.res == (PIXEL, PIXEL)
                       and (r.transform.a, r.transform.b, r.transform.d, r.transform.e) == (PIXEL, 0, 0, -PIXEL)
                       and r.nodata == q.nodata == -9999)
            if not aligned or r.descriptions != BANDS or q.descriptions != QA_BANDS:
                raise ValueError("Unexpected GEE band definitions, NoData, CRS or raster alignment.")
            return self
        except BaseException:
            self._stack.close()
            raise

    def __exit__(self, *exc):
        return self._stack.__exit__(*exc)

    def distances(self, x, y, layers=tuple(LAYERS)):
        points = sh.points(x, y)
        edge = sh.distance(points, self.query_edge)
        result = {"osm_query_edge_distance_m": edge}
        flags = []
        for layer in layers:
            indices, d = self.trees[layer].query_nearest(points, return_distance=True, all_matches=False)
            distance = np.full(len(points), np.nan)
            distance[indices[0]] = d
            result[LAYERS[layer]] = distance
            if layer != "centre_candidates":
                flag = f"osm_boundary_uncertain_{layer}"
                result[flag] = distance > edge
                flags.append(result[flag])
        result["osm_boundary_uncertain_any"] = np.logical_or.reduce(flags) if flags else np.zeros(len(points), bool)
        return pd.DataFrame(result)

    def points(self, x, y):
        """Extract exact fractional means at arbitrary projected district coordinates."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if (x.ndim != 1 or x.shape != y.shape or not len(x) or not np.isfinite(x).all()
                or not np.isfinite(y).all() or not sh.intersects_xy(self.boundary, x, y).all()):
            raise ValueError("Expected finite EPSG:32636 point arrays inside the district.")
        result = self.distances(x, y)
        means, fractions, qa = [], [], []
        t = self.raster.transform
        for xx, yy in zip(x, y):
            bounds = from_bounds(xx - RADIUS, yy - RADIUS, xx + RADIUS, yy + RADIUS, t)
            c, r = math.floor(bounds.col_off), math.floor(bounds.row_off)
            width = math.ceil(bounds.col_off + bounds.width) - c
            height = math.ceil(bounds.row_off + bounds.height) - r
            rows, cols = np.mgrid[r:r + height, c:c + width]
            win = Window(c, r, width, height)
            weights = fractional_weights(xx, yy, t.c + cols * PIXEL, t.f - rows * PIXEL)
            m, f = reduce_point(self.raster.read(window=win, masked=True, boundless=True), weights)
            q, _ = reduce_point(self.qa.read(window=win, masked=True, boundless=True), weights)
            means.append(m)
            fractions.append(f)
            qa.append(q)
        result[list(BANDS)] = np.asarray(means)
        result[[f"gee_valid_fraction_{name}" for name in BANDS]] = np.asarray(fractions)
        result[list(QA_COLUMNS)] = np.asarray(qa)
        result["gee_min_valid_fraction"] = np.min(fractions, axis=1)
        return result

    def district_window(self):
        """Smallest whole-pixel window enclosing the exact district bounds."""
        raw = from_bounds(*self.boundary.bounds, transform=self.raster.transform)
        left, top = math.floor(raw.col_off), math.floor(raw.row_off)
        return Window(left, top, math.ceil(raw.col_off + raw.width) - left,
                      math.ceil(raw.row_off + raw.height) - top)

    def centers(self, window):
        t = self.raster.window_transform(window)
        cols = t.c + (np.arange(int(window.width)) + 0.5) * PIXEL
        rows = t.f - (np.arange(int(window.height)) + 0.5) * PIXEL
        return np.meshgrid(cols, rows)

    def tiles(self, side=256):
        extent = self.district_window()
        left, top, width, height = map(int, extent.flatten())
        for row in range(top, top + height, side):
            for col in range(left, left + width, side):
                yield Window(col, row, min(side, left + width - col), min(side, top + height - row))

    def grid_tile(self, window, inside, spatial_predictors):
        """Compute only in-district rows; halo preserves support across internal tile edges."""
        x, y = self.centers(window)
        if inside.shape != x.shape or inside.dtype != np.bool_:
            raise ValueError("Tile mask must match the grid window.")
        xs, ys = x[inside], y[inside]
        if not len(xs):
            return pd.DataFrame()
        layers = tuple(layer for layer, col in LAYERS.items() if col in spatial_predictors)
        result = self.distances(xs, ys, layers)
        sampled = [name for name in BANDS if name in spatial_predictors]
        halo = Window(window.col_off - HALO, window.row_off - HALO,
                      window.width + 2 * HALO, window.height + 2 * HALO)
        crop = (slice(HALO, -HALO), slice(HALO, -HALO))
        fractions = []
        for src, indices, names in ((self.raster, [BANDS.index(name) + 1 for name in sampled], sampled),
                                    (self.qa, [1, 2], QA_COLUMNS)):
            stack = src.read(indices, window=halo, masked=True, boundless=True)
            for name, band in zip(names, stack):
                valid = ~np.ma.getmaskarray(band) & np.isfinite(band.data)
                area = correlate(valid.astype(float), self.kernel, mode="constant")[crop][inside]
                total = correlate(np.where(valid, band.data, 0).astype(float),
                                  self.kernel, mode="constant")[crop][inside]
                result[name] = np.divide(total, area, out=np.full(len(xs), np.nan), where=area > 0)
                if src is self.raster:
                    fraction = np.clip(area / self.kernel.sum(), 0, 1)
                    result[f"gee_valid_fraction_{name}"] = fraction
                    fractions.append(fraction)
        result["gee_min_valid_fraction"] = np.min(fractions, axis=0)
        return result
