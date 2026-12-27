"""Verify Step 6 deliverables, render map plates, and write the formal private report."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rasterio

from check_readiness import verify_step5
from run_mapping import WORK, HERE, rss_mib, verify_snapshot
from golbasi.geo.cartography import NAMES, render
from golbasi.geo.extraction import SpatialFeatures
from golbasi.geo.validation import validate
from golbasi.geo.valuation import NODATA, STATUS_BANDS, VALUE_BANDS, RESPONSE_BANDS
from golbasi.spatial import load_checkpoint, sha256


def json_write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def magnitude(gis):
    """Save unsigned TL/m² magnitudes as a companion to the signed comparison."""
    with rasterio.open(gis / "matched_emsal_response.tif") as source:
        profile = source.profile.copy()
        profile["count"] = 2
        with rasterio.open(gis / "matched_emsal_magnitude.tif", "w", **profile) as dest:
            dest.descriptions = ("absolute_magnitude_tl_m2_complete", "absolute_magnitude_tl_m2_conservative")
            dest.units = ("TL/m²", "TL/m²")
            dest.update_tags(**source.tags())
            for _, window in source.block_windows(1):
                delta = source.read([1, 2], window=window)
                dest.write(np.where(delta == NODATA, NODATA, np.abs(delta)), window=window)
    with rasterio.open(gis / "matched_emsal_magnitude.tif") as dest, rasterio.open(
        gis / "matched_emsal_response.tif"
    ) as source:
        assert dest.transform == source.transform and dest.crs == source.crs and dest.nodata == source.nodata
        for _, window in source.block_windows(1):
            delta = source.read([1, 2], window=window)
            np.testing.assert_array_equal(dest.read(window=window), np.where(delta == NODATA, NODATA, np.abs(delta)))


def report(run, generation, diagnostics):
    cfg = generation["configuration"]
    counts = diagnostics["coverage_support_counts"]
    dist = counts["district"]
    stats = generation["valid_valuation_stats"]
    scenarios = cfg["parcel_profiles"]
    storage = generation["gis_output_bytes"] + diagnostics["additional_gis_bytes"]
    coverage_names = [("Complete valuation", "eligible"), ("Conservative valuation", "conservative"),
                      ("Below 95% coverage", "low_coverage"), ("Missing predictor", "missing_predictor"),
                      ("Partial raster coverage", "partial_raster_flag"), ("Outside a predictor range", "range_flag"),
                      ("Far from a sampled site", "far_flag"), ("Outside range or far from a site", "range_or_far_flag"),
                      ("Selected OSM distance exceeds query-edge distance", "osm_edge_flag")]
    review_row = ""
    if "reviewed_plate_render_s" in diagnostics:
        review_row = (f"| Reviewed plate render | {diagnostics['reviewed_plate_render_s']:.1f} s |\n"
                      f"| Reviewed plate render peak RSS | {diagnostics['reviewed_plate_peak_rss_mib']:.0f} MiB |\n")
    notebook_row = ""
    if (run / "land_value_mapping_executed.execution.json").exists():
        notebook = json.loads((run / "land_value_mapping_executed.execution.json").read_text())
        notebook_row = (f"| Notebook execution wall time | {notebook['seconds']:.1f} s |\n"
                        f"| Notebook child-process peak RSS | {notebook['peak_child_rss_mib']:.0f} MiB |\n"
                        f"| Executed notebook storage | {notebook['executed_bytes']/2**20:.1f} MiB |\n")
    coverage_table = "\n".join(f"| {name} | {counts[key]:,} | {counts[key]/dist:.2%} |" for name, key in coverage_names)
    rows = []
    for s in scenarios:
        name = s["id"]
        label = NAMES[name]
        if name == cfg["limited_direct_training_support"]:
            label += " (limited direct support)"
        est = stats[name]
        ix = diagnostics["index_medians"][name]
        support = generation["scenario_support"][name]
        rows.append(f"| {label} | {s['parcel_area_m2']:,} | {s['emsal']:.2f} | {support['listings']} / "
                    f"{support['related_groups']} | {est['complete']['median']:,.2f} | {est['conservative']['median']:,.2f} | "
                    f"{ix['complete_scenario_index']:.6f} | {ix['fixed_baseline_index']:.2f} |")
    table = "\n".join(rows)
    delta = diagnostics["matched_response_stats"]
    signed = delta["asking_delta_tl_m2_complete"]
    pc = delta["asking_delta_pct_complete"]
    delta_cons = delta["asking_delta_tl_m2_conservative"]
    pc_cons = delta["asking_delta_pct_conservative"]
    fixed = stats[cfg["baseline"]]["complete"]["median"]
    bands = "\n".join(f"{i}. `{name}`" for i, name in enumerate(VALUE_BANDS, 1))
    response_bands = "\n".join(f"{i}. `{name}`" for i, name in enumerate(RESPONSE_BANDS, 1))
    flag_bands = "\n".join(f"{i}. `{name}`" for i, name in enumerate(STATUS_BANDS, 1))
    counts_gis = diagnostics["geopackage"]
    report = rf"""# Step 6 | Gölbaşı land value mapping

**A GIS and ML-Based Land Parcel Valuation System for Decision Support**  
CME434 Geographic Information Systems · Karabük University  
Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab  
Private academic output · {generation['started_utc'][:10]}

## Summary

The 30 m EPSG:32636 district grid has **{dist:,}** in-district cell centres. All three reference parcels
have **{counts['eligible']:,}** complete-map predictions and **{counts['conservative']:,}** conservative-map
predictions each. The complete product retains valid predictions in weak-support areas and keeps their flags.
The conservative product masks flagged cells and requires full coverage in the selected raster bands.
**{counts['range_or_far_flag']/dist:.2%}** of district centres fail either the predictor-range or the
training-site distance rule. Coverage and training support mean different things.

The saved **19-predictor LightGBM** applies training-time preprocessing, predicts on the natural log
of asking TL/m², and returns `exp(log_prediction)` without smearing. The mapping run used no new training
data or external services. It verified all **{generation['snapshot_files_pre_and_post_verified'][0]}**
snapshot files and **{generation['model']['verified_original_artifacts']}** original Step 5 artifacts
including the pipeline before and after generation.

## Study area, sources and spatial methods

The approved district geometry was transformed from EPSG:4326 to EPSG:32636. The aligned grid is
**{generation['grid']['width']:,} × {generation['grid']['height']:,}** pixels with upper-left origin
**{generation['grid']['transform'][2]:,.0f} m E, {generation['grid']['transform'][5]:,.0f} m N**.
The exact district boundary decides inclusion by cell centre. All full raster footprints are
retained in the GeoTIFFs. NoData fills the remainder of the rectangular window.

Nine selected raster predictors come from Sentinel-2 SR Harmonized (Jun–Sep 2026), VIIRS monthly
2025, SRTM (Feb 2000) and ESA WorldCover 2021. JRC GHSL diagnostics and layer definitions remain
in the approved source archive. Input pixels are 30 m in the mapping export. The source scales
differ, especially VIIRS at approximately 464 m natively. Each predictor is a fractional valid-area
weighted mean over a 150 m projected buffer (256-edge ring). Numerical support uses the overlap
area of valid source pixels divided by the entire buffer footprint. The precomputed 11 × 11
weights were applied within 256 × 256 tiles with five-pixel halos. Coverage and cloud/VIIRS QA
remain separate from the model. Full weighted coverage means at least \(1-10^{{-10}}\) in the
lowest-coverage selected band.

OSM road, transport, school, water and centre distances are measured from the cell centre to
the nearest actual approved geometry. Proposed railway features stay excluded. The centre is
the approved place node 270059039. The extract includes a 10 km buffer around the boundary.
© OpenStreetMap contributors, ODbL. [OpenStreetMap copyright and licence](https://www.openstreetmap.org/copyright)

The readiness checks compared 38 spatial fields and QA values across all 289 original points and
found a maximum absolute discrepancy of \(4.94\times10^{{-9}}\) in source units. Original pin
predictions were bit-identical with reconstructed predictors. The tiled kernel matched direct
extraction at 72 grid centres and at 24 additional centres with partial coverage. Final delivery
validation also recomputed all three predictions at {diagnostics['recomputed_prediction_centres']}
sampled grid centres using the direct extractor.

## Coverage and support

| Fixed rule or diagnostic | District centres | Share |
|---|---:|---:|
{coverage_table}

Complete valuation requires every predictor to be available and finite, a valid reference
profile, and weighted coverage **≥95% in every selected raster band**. Missing input values are
excluded before calling the pipeline. The flag counts overlap. The conservative mask keeps
eligible cells only when all selected bands have full coverage and there are no range, site-distance
or selected OSM edge flags. It is a stricter coverage and applicability view with unchanged underlying
predictions wherever both maps report a value. Its medians describe a geographically selected subset
and can be higher than the complete district medians. Ring-like transitions and other abrupt patterns
can arise from distance-based tree splits; the maps do not delineate observed market boundaries.

The site-distance flag uses **{generation['sample_distance_threshold_m']:,.3f} m** internally
(approximately **1.48 km**). It is the 95th percentile of nearest-**other**-site distances among
the 283 unique approved projected training sites. This benchmark estimates the observed spacing
between most sampled sites without relying on claims about error. It is not an optimal or validated
radius. The 1 km separation used for cross-validation addresses a different question. Predictor
range flags compare each selected spatial feature with the training min and max and use a
2 × 10⁻⁸ rounding allowance. Individual min/max tests cannot establish joint covariate support.

![District coverage and model support](figures/coverage_and_training_support.png)

## Approved profiles and valuation

All profiles use advertised **Konut**, **Gabari 6.50 m** and **Müstakil Tapulu**. The assumptions
apply to a hypothetical reference parcel at each centre and carry no claim about zoning, legal
development rights, or cadastral boundaries at that location.

| Scenario | Area (m²) | Emsal | Exact listings / related groups | Complete median (TL/m²) | Conservative median (TL/m²) | Complete scenario index median | Fixed-baseline index median |
|---|---:|---:|---:|---:|---:|---:|---:|
{table}

The compact residential scenario has only four exact matches in three related groups. Its
low direct support is flagged in the map titles. Scenario-specific index = \(100\hat y/m_s\),
where \(m_s\) is the median of complete district predictions for scenario \(s\). Each complete
scenario index has median 100. Conservative layers preserve the same denominators for consistent
interpretation, so their subsets may have different medians. For cross-scenario comparison,
replace \(m_s\) with the fixed baseline complete median **{fixed:,.2f} TL/m²**. Related maps use
common legends and display model predictions as asking-price guidance.

![Baseline asking-price plates](figures/konut_1500_e015_asking_price.png)

[Matched Emsal asking-price maps](figures/konut_1500_e020_asking_price.png) ·
[Compact residential asking-price maps](figures/konut_1000_e030_asking_price.png) ·
[Scenario-normalized indexes](figures/scenario_price_indexes.png) ·
[Fixed-baseline indexes](figures/fixed_baseline_price_indexes.png)

## Matched Emsal comparison

The matched comparison changes only Emsal from **0.15 to 0.20**, holding area, identity of
the reference parcel attributes and spatial inputs fixed. Signed currency difference is
\(\hat y_{{0.20}}-\hat y_{{0.15}}\). Percentage difference divides that signed change by
\(\hat y_{{0.15}}\) at the same cell and multiplies by 100. A companion raster stores the
unsigned currency magnitude. The baseline-denominated index difference also uses the fixed
district baseline median. The complete comparison's median signed change is **{signed['median']:,.2f} TL/m²**
(**{pc['median']:.2f}%** median percentage change). It has **{signed['positive']:,}** positive,
**{signed['negative']:,}** negative and **{signed['zero']:,}** unchanged cells. The conservative
subset's median signed change is **{delta_cons['median']:,.2f} TL/m²** (**{pc_cons['median']:.2f}%**).
The differences describe how this fitted model responds to these inputs. They provide no
causal estimate of the effect of rezoning or changing a property's development rights.

![Matched Emsal model response](figures/matched_emsal_response.png)

## GIS deliverables and quality assurance

- Each `gis/*_valuation.tif` uses six bands, listed below. The complete and conservative arrays
  use identical geometry, and conservative values equal complete values where retained.
- `gis/matched_emsal_response.tif` contains signed changes in TL/m², percentages and baseline index
  points. `gis/matched_emsal_magnitude.tif` stores unsigned TL/m² changes for both masks.
- `gis/support_flags.tif` stores independent range, distance, raster and OSM flag bands, plus
  eligibility and number of out-of-range predictors. District and valuation-status codes use
  0 outside the district. Other flag bands use 255 as NoData outside the district. Valuation-status
  codes are 1 eligible, 2 inadequate raster coverage and 3 missing predictor.
- `gis/coverage_diagnostics.tif` stores minimum selected coverage, distance to a sampled site,
  the two GEE QA means and nine per-band coverage fractions. All floating-point map bands use −9999
  for NoData. High coverage does not override the training support flags.
- `gis/valuation_grid.gpkg` contains the district boundary and **{counts_gis['eligible_unique_centres']:,}**
  unique valid cell-centre points with local grid row/column, three scenario valuations and
  indexes, flag columns and matched-Emsal changes. Its exported numeric attributes use float32
  for storage. The GeoTIFFs are the cell-footprint and full-precision prediction reference.
  QA verified the vector CRS, row/column uniqueness, conservative count and coordinates/values
  of {counts_gis['raster_values_compared']} sampled GIS rows.

Final QA independently regenerated the centre-in-district mask across the window, compared
each output raster's CRS, shape, affine transform and NoData value, checked the support mask
logic and all prediction/response band relationships, and verified complete index medians.
The numeric evidence is in [validation.json](validation.json).

### Scenario band order

{bands}

### Signed matched-Emsal band order

{response_bands}

### Support flag band order

{flag_bands}

## Limitations and execution

Step 5 nested spatial evaluation gave pooled R² **0.156**, RMSE **18,977.38 TL/m²**, and MAE
**8,307.46 TL/m²**. Three folds had negative R², and fold 5 had RMSE **27,802.93 TL/m²** with
pronounced underprediction. The 289 asking-price listings have provisional pins, and the
full-data fit has no independent holdout. Raster inputs vary in source date and native
resolution. Conservative maps do not establish accurate valuations for the retained area.
The estimates provide asking-price guidance only and do not constitute a licensed appraisal. No legal appraisal or prediction/confidence
interval is supplied.

| Measured run statistic | Value |
|---|---:|
| Tiled extraction and prediction | {generation['timing']['tiled_extraction_prediction_s']:.1f} s |
| District normalization and GIS export | {generation['timing']['normalize_and_export_s']:.1f} s |
| Generation wall time including source checks | {generation['generation_wall_s']:.1f} s |
| Generation peak process RSS | {generation['generation_peak_rss_mib']:.0f} MiB |
| Verification and map-plate wall time | {diagnostics['finalization_wall_s']:.1f} s |
| Verification and map-plate peak process RSS | {diagnostics['finalization_peak_rss_mib']:.0f} MiB |
{review_row}{notebook_row}| Final GIS file storage | {storage/2**20:.1f} MiB |
| Map plate storage | {diagnostics['figure_bytes']/2**20:.1f} MiB |

Generation and finalization ran in separate processes. Memory figures are measured process
peaks rather than additive estimates. See the runnable [workflow](../README.md), the
[approved scenario configuration](../scenarios_approved.json) and [generation metadata](generation.json).
Step 6 is ready for approval. Step 7 has not started.
"""
    with (run / "STEP6_REPORT.md").open("x") as f:
        f.write(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(HERE) or (run / "validation.json").exists() or (run / "figures").exists():
        raise ValueError("Use an unfinished private Step 6 generation directory.")
    started = perf_counter()
    generation = json.loads((run / "generation.json").read_text())
    data, policy, _, _, source = load_checkpoint(WORK.parent)
    pipeline, _, _ = verify_step5(data, policy, source)
    print("Checking spatial support, raster arithmetic and indexed GIS rows.", flush=True)
    with SpatialFeatures(WORK.parent) as extractor:
        assert extractor.hashes == generation["approved_input_sha256"]
        diagnostics = validate(run, extractor, pipeline, generation)
    print("GIS validation passed. Writing publication map plates.", flush=True)
    magnitude(run / "gis")
    render(run, generation)
    sample_count = verify_snapshot()
    verify_step5(data, policy, source)
    diagnostics.update({
        "approved_snapshot_files_verified": sample_count, "original_step5_artifacts_verified": 28,
        "finalization_wall_s": perf_counter() - started, "finalization_peak_rss_mib": rss_mib(),
        "additional_gis_bytes": (run / "gis/matched_emsal_magnitude.tif").stat().st_size,
        "figure_bytes": sum(p.stat().st_size for p in (run / "figures").iterdir()),
    })
    json_write(run / "validation.json", diagnostics)
    report(run, generation, diagnostics)
    delivery = {p.relative_to(run).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                for p in sorted(run.rglob("*")) if p.is_file()}
    json_write(run / "delivery_manifest.json", {"files": delivery, "bytes": sum(i["bytes"] for i in delivery.values())})
    print(f"Finalized {len(delivery)} files, {sum(i['bytes'] for i in delivery.values())/2**20:.1f} MiB.", flush=True)


if __name__ == "__main__":
    main()
