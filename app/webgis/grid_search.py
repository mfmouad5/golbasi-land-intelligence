"""Bounded, tile-wise reference-location search without loading a GeoPackage."""
from functools import lru_cache
import heapq

import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio

from .cartography import index_class
from .core import SCENARIOS, STEP6

COLUMNS = ("grid_row", "grid_col", "latitude", "longitude", "reference_area_m2",
           "predicted_tl_m2", "modeled_total_tl", "price_index", "conservative")


@lru_cache(maxsize=32)
def search(profile, conservative, budget, price, category, size, page, min_support=False):
    profiles = {p["id"]: p for p in SCENARIOS["parcel_profiles"]}
    if profile not in profiles or not 1 <= size <= 100 or not 1 <= page <= 200:
        raise ValueError("Invalid profile, page or page size.")
    area = profiles[profile]["parcel_area_m2"]
    limit = min(budget / area if budget else np.inf, price if price else np.inf)
    transformer = Transformer.from_crs(32636, 4326, always_xy=True)
    count, best, capacity = 0, [], size * page
    gis = STEP6 / "gis"
    with rasterio.open(gis / f"{profile}_valuation.tif") as src, rasterio.open(gis / "support_flags.tif") as support:
        for _, win in src.block_windows(1):
            unit, idx = src.read([1, 3], window=win, masked=True).filled(np.nan)
            safe = support.read(8, window=win) == 1
            valid = np.isfinite(unit) & (unit > 0) & (unit <= limit)
            if conservative or min_support:
                valid &= safe
            if category is not None:
                valid &= index_class(idx) == category
            rows, cols = np.where(valid)
            count += len(rows)
            if len(rows) == 0:
                continue
            order = np.argsort(unit[rows, cols], kind="stable")[:capacity]
            for i in order:
                r, c = rows[i], cols[i]
                row, col = int(r + win.row_off), int(c + win.col_off)
                item = (-float(unit[r, c]), -row, -col, float(idx[r, c]), bool(safe[r, c]))
                if len(best) < capacity:
                    heapq.heappush(best, item)
                elif item > best[0]:
                    heapq.heapreplace(best, item)
        chosen = sorted(best, reverse=True)[(page - 1) * size:]
        output = []
        for negative_price, negative_row, negative_col, index, safe in chosen:
            unit, row, col = -negative_price, -negative_row, -negative_col
            x, y = src.xy(row, col)
            lon, lat = transformer.transform(x, y)
            output.append((row, col, lat, lon, area, unit, unit * area, index, safe))
    return count, pd.DataFrame(output, columns=COLUMNS)
