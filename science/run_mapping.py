"""Generate the approved Step 6 raster and vector deliverables in a new private run."""
import argparse
import os
from datetime import UTC, datetime
import json
from pathlib import Path
import platform
import resource
from time import perf_counter

import numpy as np
import pandas as pd

from check_readiness import verify_step5
from golbasi.geo.extraction import EPSG, PIXEL, SpatialFeatures
from golbasi.geo.valuation import PARCEL, generate
from golbasi.spatial import load_checkpoint, sha256

WORK = Path(os.environ["GOLBASI_SCIENTIFIC_WORK"]).resolve() if "GOLBASI_SCIENTIFIC_WORK" in os.environ else Path(__file__).resolve().parents[1]
HERE = WORK / "stage6"


def verify_snapshot():
    rows = pd.read_csv(WORK / "inventory/file_inventory.csv").fillna("")
    prefix = "Codex_Golbasi_Handover/approved_snapshot/"
    recorded = {row.path: row.sha256 for row in rows.itertuples() if row.path.startswith(prefix)}
    snapshot = WORK.parent / "approved_snapshot"
    actual = {p.relative_to(WORK.parent.parent).as_posix(): sha256(p) for p in snapshot.rglob("*") if p.is_file()}
    if recorded != actual:
        raise ValueError("The approved snapshot inventory changed.")
    return len(actual)


def verify_config(data, schema, config):
    rules = config["common_rules"]
    if (config["status"] != "user_approved" or rules["pixel_size_m"] != PIXEL or rules["crs"] != f"EPSG:{EPSG}"
            or rules["minimum_selected_raster_weighted_coverage"] != .95):
        raise ValueError("Mapping requires approved 30 m UTM 36N scenarios and a 95% coverage minimum.")
    scenarios = config["parcel_profiles"]
    ids = {s["id"] for s in scenarios}
    if len(scenarios) != 3 or len(ids) != 3 or not {
            config["baseline"], config["matched_emsal"], config["limited_direct_training_support"]} == ids:
        raise ValueError("Expected the three approved scenarios.")
    baseline, comparison = (
        next(s for s in scenarios if s["id"] == config[id_key]) for id_key in ("baseline", "matched_emsal")
    )
    if baseline["emsal"] == comparison["emsal"] or any(
            baseline[k] != comparison[k] for k in PARCEL if k != "emsal"):
        raise ValueError("Matched Emsal scenario differs in another parcel attribute.")
    support = {}
    for s in scenarios:
        if set(s) != {*PARCEL, "id"}:
            raise ValueError("Scenario attributes must match the verified parcel schema.")
        for field in schema["inputs"]:
            name = field["name"]
            if name in PARCEL and field["type"] == "category" and s[name] not in field["training_levels"]:
                raise ValueError(f"Unknown category for {name}.")
        mask = np.logical_and.reduce([data[name].eq(s[name]).to_numpy() for name in PARCEL])
        rows = data.loc[mask]
        if rows.empty:
            raise ValueError(f"Scenario has no exact joint match in observed data: {s['id']}")
        support[s["id"]] = {"listings": len(rows), "related_groups": rows.related_group.nunique(),
                            "outer_folds": rows.cv_fold.nunique()}
    return support


def rss_mib():
    native = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return native / (2**20 if platform.system() == "Darwin" else 1024)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    output = args.output.resolve()
    if output == HERE or not output.is_relative_to(HERE):
        raise ValueError("Use a new run directory under private Stage 6.")
    started = perf_counter()
    stamp = datetime.now(UTC).isoformat()
    output.mkdir(parents=True)
    gis = output / "gis"
    gis.mkdir()
    pre = verify_snapshot()
    data, policy, _, _, hashes = load_checkpoint(WORK.parent)
    pipeline, schema, model = verify_step5(data, policy, hashes)
    cfg_path = HERE / "scenarios_approved.json"
    config = json.loads(cfg_path.read_text())
    support = verify_config(data, schema, config)
    with SpatialFeatures(WORK.parent) as extractor:
        print("Verified approved inputs, scenarios, snapshot and saved model. Starting district mapping.", flush=True)
        summary, site_threshold, timings = generate(extractor, pipeline, schema, data, config, gis)
        window = extractor.district_window()
        transform = list(extractor.raster.window_transform(window))[:6]
        local_hashes = extractor.hashes
    post = verify_snapshot()
    verify_step5(data, policy, hashes)
    result = {"started_utc": stamp, "finished_utc": datetime.now(UTC).isoformat(), "platform": platform.platform(),
              "model": model, "configuration": config, "configuration_sha256": sha256(cfg_path),
              "scenario_support": support, "valid_valuation_stats": summary, "sample_distance_threshold_m": site_threshold,
              "approved_input_sha256": local_hashes, "grid": {"crs": f"EPSG:{EPSG}", "pixel_m": PIXEL,
                 "source_window_col_row_width_height": list(window.flatten()), "transform": transform,
                 "width": int(window.width), "height": int(window.height)},
              "snapshot_files_pre_and_post_verified": [pre, post], "timing": timings,
              "generation_wall_s": perf_counter() - started, "generation_peak_rss_mib": rss_mib(),
              "gis_output_bytes": sum(f.stat().st_size for f in gis.rglob("*") if f.is_file())}
    (output / "generation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    print(json.dumps({k: result[k] for k in ("timing", "generation_wall_s", "generation_peak_rss_mib", "gis_output_bytes")}),
          flush=True)


if __name__ == "__main__":
    main()
