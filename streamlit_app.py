"""Community Cloud entrypoint for the restricted reference-valuation app."""
import os
from pathlib import Path
import runpy
import sys
import tempfile

for name, value in {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "GDAL_CACHEMAX": "24"}.items():
    os.environ[name] = value

import streamlit as st
import requests

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "src")]

from webgis.cloud_assets import ARCHIVE_SHA256, MANIFEST_SHA256, provision

os.environ["GOLBASI_MAP_TRANSPORT"] = "streamlit"
os.environ["GOLBASI_ASSET_MANIFEST_SHA256"] = MANIFEST_SHA256

@st.cache_resource(show_spinner="Verifying local GIS and model files…")
def assets():
    local = os.environ.get("GOLBASI_ASSETS")
    if local:
        return provision(Path(local).expanduser(), existing_only=True)
    cache = Path(tempfile.gettempdir()) / f"golbasi-{os.getuid()}" / ARCHIVE_SHA256[:16]
    return provision(cache, local_archive=os.environ.get("GOLBASI_ASSET_ARCHIVE"))

try:
    os.environ["GOLBASI_ASSETS"] = str(assets())
except (ValueError, OSError, KeyError, TypeError, requests.RequestException):
    st.title("Gölbaşı Land Intelligence")
    st.error("Verified runtime assets are unavailable. Check the operator setup and retry.")
    st.caption("CME434 · Karabük University · Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab")
    st.caption("Mouad FADIL · Mamadou Thiandoum · Ezzaldeen SHARAHA · Abdulmalek Alghazawi")
    st.stop()

runpy.run_path(str(ROOT / "app/app.py"), run_name="__main__")
