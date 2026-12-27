import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from webgis import assets
from webgis.bootstrap import extract
from webgis.cartography import index_class
from webgis.core import fair_price


def test_index_boundaries():
    np.testing.assert_array_equal(index_class([79, 80, 94, 95, 105, 106, 125, 126]), [0, 1, 1, 2, 2, 3, 3, 4])


def test_fair_price_units_and_inclusive_threshold():
    for asking in (85000, 115000):
        result = fair_price(asking, 100, 1000)
        assert result["asking_tl_m2"] == asking / 100
        assert result["assessment"] == "Within fair band"
    assert fair_price(116000, 100, 1000)["assessment"] == "Overpriced relative to model"
    with pytest.raises(ValueError):
        fair_price(1, 0, 10)


def test_pack_fail_closed(tmp_path, monkeypatch):
    pack = tmp_path / "pack"
    pack.mkdir()
    contract = tmp_path / "contract.json"
    contract.write_text('{"required_files":["example.bin"]}')
    monkeypatch.setattr(assets, "CONTRACT", contract)
    (pack / "example.bin").write_bytes(b"synthetic")
    expected = hashlib.sha256(b"synthetic").hexdigest()
    manifest = pack / "assets.json"
    manifest.write_text(json.dumps({"files": {"example.bin": expected}}))
    try:
        assert assets.verify_assets(pack, assets.digest(manifest)) == {"example.bin": expected}
        assets.verify_assets.cache_clear()
        with pytest.raises(ValueError, match="manifest"):
            assets.verify_assets(pack, "0" * 64)
        (pack / "unexpected.csv").write_text("test")
        with pytest.raises(ValueError, match="missing files"):
            assets.verify_assets(pack)
    finally:
        assets.verify_assets.cache_clear()


def test_bootstrap_rejects_paths_outside_contract(tmp_path):
    p = tmp_path / "synthetic.zip"
    with ZipFile(p, "w") as archive:
        archive.writestr("../outside", "synthetic")
    with pytest.raises(ValueError, match="allowlist"):
        extract(p, tmp_path / "pack")
    assert not (tmp_path / "outside").exists()


def test_spatial_evidence_counts():
    root = Path(__file__).resolve().parents[1]
    result = json.loads((root / "evidence/coverage_summary.json").read_text())
    counts = result["coverage_support_counts"]
    assert counts["district"] == counts["eligible"] + counts["low_coverage"]
    assert counts["conservative"] <= counts["eligible"]
    assert all(v["complete_scenario_index"] == pytest.approx(100) for v in result["index_medians"].values())
