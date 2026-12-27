"""Same-origin PNG delivery backed by bounded, local GeoTIFF windows."""
from functools import lru_cache
from io import BytesIO
import json
import math

from affine import Affine
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from .core import SCENARIOS, STEP6, HANDOVER
from .cartography import colours, index_class
from golbasi.geo.extraction import BANDS

SIZE = 256
WORLD = math.pi * 6378137
PROFILE_IDS = {row["id"] for row in SCENARIOS["parcel_profiles"]}
CLASSES = {
    "tl": (2500, 7500), "index": (75, 125), "fixed": (75, 125),
}
PALETTES = {
    "tl": np.array([(36,62,98),(32,119,139),(45,159,123),(224,186,81)], dtype=float),
    "index": np.array([(49,82,128),(87,149,167),(222,236,218),(229,154,77),(158,66,53)], dtype=float),
    "fixed": np.array([(49,82,128),(87,149,167),(222,236,218),(229,154,77),(158,66,53)], dtype=float),
}


def source_for(runtime, version):
    if version != "approved":
        raise ValueError("Unknown model version.")
    return STEP6 / "gis"


def tile_url(version, scenario, kind, mode, value_class="all"):
    # An origin-relative route works from a remote browser through the same gateway.
    return f"/geo/tiles/{version}/{scenario}/{kind}/{mode}/{value_class}/{{z}}/{{x}}/{{y}}.png"


def bounds_for(z, x, y):
    if not 0 <= z <= 17 or not 0 <= x < 2**z or not 0 <= y < 2**z:
        raise ValueError("Invalid tile coordinate.")
    width = 2 * WORLD / (2**z)
    return -WORLD+x*width, WORLD-y*width, width


def _png(rgba):
    stream = BytesIO()
    Image.fromarray(rgba).save(stream, format="PNG", compress_level=2)
    return stream.getvalue()


EMPTY = _png(np.zeros((SIZE, SIZE, 4), dtype="uint8"))


@lru_cache(maxsize=256)
def tile(runtime, version, scenario, kind, mode, value_class, z, x, y):
    if scenario not in PROFILE_IDS or kind not in {*CLASSES, "support", "sentinel", *BANDS} or mode not in ("full", "safe"):
        raise ValueError("Invalid map layer.")
    if value_class not in ("all", "low", "middle", "high", "below", "above"):
        raise ValueError("Invalid value class.")
    left, top, width = bounds_for(z, x, y)
    scale = width / SIZE
    transform = Affine(scale, 0, left, 0, -scale, top)
    gis = source_for(runtime, version)
    data_dir=HANDOVER/"approved_snapshot/inputs"
    if kind=="sentinel":
        path=data_dir/"Golbasi_Sentinel2_RGB_2026-12-18.tif"
    elif kind in BANDS:
        path=data_dir/"Golbasi_gee_features_30m.tif"
    else:
        path=gis/("support_flags.tif" if kind=="support" else f"{scenario}_valuation.tif")
    with rasterio.open(path) as src, WarpedVRT(src, crs="EPSG:3857", transform=transform, width=SIZE,
                                              height=SIZE, resampling=Resampling.nearest) as vrt:
        if kind=="sentinel":
            pixels=vrt.read([1,2,3]).transpose(1,2,0)
            return _png(np.dstack((pixels,np.where(pixels.any(axis=2),255,0).astype("uint8"))))
        if kind in BANDS:
            import matplotlib
            ranges=((-0.1,.6),(-.35,.2),(-.6,.35),(0,100),(950,1500),(0,30),(0,1),(0,1),(0,1),(-1000,10000))
            cmaps=("YlGn","magma","BrBG","inferno","terrain","cividis","magma","YlGn","YlGn","coolwarm")
            i=BANDS.index(kind)
            r=vrt.read(i+1,masked=True)
            lo,hi=ranges[i]
            rgba=matplotlib.colormaps[cmaps[i]](np.clip((r.filled(lo)-lo)/(hi-lo),0,1),bytes=True)
            rgba[np.ma.getmaskarray(r),3]=0
            return _png(rgba)
        if kind == "support":
            status, out, far, partial, osm, safe = vrt.read([2,3,4,5,7,8])
            valid = (status >= 1) & (status <= 3)
            if not valid.any():
                return EMPTY
            rgba = np.zeros((SIZE, SIZE, 4), dtype="uint8")
            rgba[valid] = (21, 148, 124, 65)
            rgba[valid & ((out == 1) | (far == 1) | (osm == 1) | (partial == 1))] = (232, 157, 50, 140)
            rgba[valid & (status != 1)] = (174, 46, 69, 190)
            rgba[valid & (safe == 1)] = (21, 148, 124, 72)
            return _png(rgba)
        band = {"tl": 1, "index": 3, "fixed": 5}[kind] + (mode == "safe")
        values = vrt.read(band, masked=True)
    valid = ~np.ma.getmaskarray(values) & (values.data > 0) & np.isfinite(values.data)
    if value_class!="all":
        if kind=="tl":
            lo,hi=CLASSES[kind]
            valid &= {"low":values.data<lo,"middle":(values.data>=lo)&(values.data<=hi),
                      "high":values.data>hi}.get(value_class,False)
        else:
            selected={"low":0,"below":1,"middle":2,"above":3,"high":4}[value_class]
            valid &= index_class(values.data)==selected
    if not valid.any():
        return EMPTY
    rgba = np.zeros((SIZE,SIZE,4),dtype="uint8")
    rgba[valid,:3], rgba[valid,3] = colours(values.data[valid],kind),255
    return _png(rgba)
