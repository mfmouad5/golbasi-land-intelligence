"""Shared raster and legend rules used by the gateway and Streamlit."""
from functools import lru_cache

import numpy as np

from .core import STEP6

INDEX_NAMES = ("Low", "Below median", "Median tier", "Above median", "High")
INDEX_LABELS = ("<80","80–<95","95–105",">105–125",">125")
INDEX_COLOURS = ("#2166AC","#67A9CF","#E6F598","#FDAE61","#B2182B")
PRICE_COLOURS = ("#12584F","#72B88A","#F5ECA4","#EA903D","#9B2234")
ASSESSMENT_COLOURS = ("#258A58","#E5BD3E","#CB404C","#8793A3")
ASSESSMENT_NAMES = ("Below modeled range","Within modeled range","Above modeled range","Assessment unavailable")


def rgb(hexes):
    return np.array([tuple(bytes.fromhex(h[1:])) for h in hexes],dtype="uint8")


@lru_cache(maxsize=1)
def price_limits():
    import json
    table=json.loads((STEP6/"generation.json").read_text())["valid_valuation_stats"]
    return min(v["complete"]["p05"] for v in table.values()), max(v["complete"]["p95"] for v in table.values())


def index_class(values):
    v=np.asarray(values)
    return np.select([v<80,v<95,v<=105,v<=125],[0,1,2,3],default=4)


def colours(values, kind):
    if kind in ("index","fixed"):
        return rgb(INDEX_COLOURS)[index_class(values)]
    low, high=price_limits()
    palette=rgb(PRICE_COLOURS)
    breaks=np.linspace(low,high,len(palette))
    return np.column_stack([np.interp(values,breaks,palette[:,i]) for i in range(3)]).astype("uint8")
