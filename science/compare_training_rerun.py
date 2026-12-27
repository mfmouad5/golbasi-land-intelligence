"""Compare a separate authorized run, allowing table-only float roundoff."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from golbasi.spatial import sha256



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--rerun", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    original = work / "stage5" / "step5-run-01"
    rerun = args.rerun.resolve()
    if rerun == original or not rerun.is_relative_to(work / "stage5"):
        parser.error("Supply a distinct reproducibility run inside private stage5.")
    preserved = json.loads((work / "reproducibility/original_run_hashes.json").read_text())
    current = {p.relative_to(original).as_posix(): sha256(p) for p in original.rglob("*") if p.is_file()}
    if current != preserved:
        raise RuntimeError("Original run artifacts changed.")
    # Discrete design outputs and the selected model's prediction and SHAP
    # artifacts should match byte for byte in this verified environment.
    exact_names = [
        "split_audit.csv", "split_roles_PRIVATE.csv", "nested_selection_by_fold.csv",
        "reload_reference_PRIVATE.csv", "shap_importance.csv", "shap_oof_grouped_PRIVATE.csv",
        "shap_oof_encoded_PRIVATE.csv", "shap_final_training_examples_PRIVATE.csv",
        "prediction_schema.json", "search_specification.json",
        "flagged_oof_sensitivity.csv",
    ]
    for name in exact_names:
        if sha256(rerun / name) != preserved[name]:
            raise RuntimeError(f"Exact reproduction check failed: {name}")

    # Parallel tree aggregation can introduce floating-point roundoff. Verify
    # discrete fields exactly, check float columns with a tight tolerance,
    # and record what actually differed. Timings are excluded.
    comparisons = {
        "final_tuning_comparison.csv": [],
        "inner_tuning_log.csv": ["seconds"], "refit_log.csv": ["fit_seconds"],
        "model_comparison_pooled.csv": [], "model_comparison_by_fold.csv": [],
        "oof_predictions_PRIVATE.csv": [],
    }
    deltas = {}
    for name, timings in comparisons.items():
        first, second = (pd.read_csv(directory / name).drop(columns=timings) for directory in (original, rerun))
        pd.testing.assert_index_equal(first.columns, second.columns)
        numeric_deltas = {}
        for column in first.columns:
            values, repeated = first[column], second[column]
            if pd.api.types.is_float_dtype(values):
                np.testing.assert_allclose(values, repeated, atol=1e-9, rtol=1e-12,
                                           err_msg=f"{name}: {column}")
                delta = float((values - repeated).abs().max())
                if delta > 0:
                    numeric_deltas[column] = delta
            else:
                pd.testing.assert_series_equal(values, repeated, check_exact=True)
        deltas[name] = numeric_deltas
    canonical = json.loads((original / "model_metadata.json").read_text())
    repeated = json.loads((rerun / "model_metadata.json").read_text())
    for name in ("source_sha256", "code_sha256", "config_sha256", "requirements_sha256",
                 "selected_arm", "selected_hyperparameters", "final_inner_selection_rmse_tl_m2", "shap"):
        if repeated[name] != canonical[name]:
            raise RuntimeError(f"Separate rerun differs in metadata: {name}")
    for run, metadata in ((original, canonical), (rerun, repeated)):
        if (not metadata["reload"]["bitwise_equal"]
                or sha256(run / "final_pipeline.joblib") != metadata["reload"]["pipeline_sha256"]):
            raise RuntimeError("Reload evidence failed for a trusted run.")
    first, second = (pd.read_csv(directory / "reload_reference_PRIVATE.csv").prediction_tl_m2.to_numpy()
                     for directory in (original, rerun))
    print(json.dumps({
        "preserved_original_files": len(preserved), "deterministic_files_byte_identical": len(exact_names),
        "exact_discrete_comparisons": True, "numeric_tolerances": {"atol": 1e-9, "rtol": 1e-12},
        "nonzero_float_deltas_by_file_and_column": deltas, "selected_arm": repeated["selected_arm"],
        "maximum_absolute_final_prediction_difference_tl_m2": float(np.max(np.abs(first - second))),
        "maximum_absolute_oof_prediction_difference_tl_m2": max(deltas["oof_predictions_PRIVATE.csv"].values(), default=0.0),
        "joblib_bytes_equal": sha256(rerun / "final_pipeline.joblib") == preserved["final_pipeline.joblib"],
        "rerun_seconds": repeated["total_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
