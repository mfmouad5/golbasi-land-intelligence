"""Execute the approved Stage 5 comparison and create private evaluation artifacts."""
import argparse
import os
import json
import logging
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from . import evaluation as ev
from .modeling import ARMS, SEARCH, REFERENCE, arm_name, choose, columns_for, make_pipeline, predict_checked, tune
from .report import write_report
from .spatial import SpatialCV, load_checkpoint, sha256

WORK = Path(os.environ["GOLBASI_SCIENTIFIC_WORK"]).resolve() if "GOLBASI_SCIENTIFIC_WORK" in os.environ else Path(__file__).resolve().parents[2]
HANDOVER = WORK.parent
LOG = logging.getLogger(__name__)
PACKAGES = ("scikit-learn", "xgboost", "lightgbm", "shap", "geopandas", "rasterio",
            "numpy", "pandas", "scipy", "matplotlib", "joblib", "threadpoolctl")


def json_file(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def split_rows(context, splits, cv, data):
    summary, assignments = [], []
    for fold, split in enumerate(splits, 1):
        summary.append({"context": context, "split": fold, "spatial_seed": split.seed,
                        "train_n": len(split.train), "validation_n": len(split.test),
                        "excluded_n": len(split.excluded), "min_distance_m": cv.validate(split)})
        for role, indices in (("train", split.train), ("validation", split.test), ("buffer_excluded", split.excluded)):
            assignments.extend({"context": context, "split": fold, "point_id": data.point_id.iloc[i],
                                "role": role} for i in indices)
    return summary, assignments


def fit(pipeline, features, y, train):
    started = perf_counter()
    pipeline.fit(features.iloc[train], y[train])
    return perf_counter() - started


def model_timing(context, result, seconds):
    return {"context": context, "arm": arm_name(result.arm), "trial": result.index,
            "inner_rmse_tl_m2": result.rmse, "fit_seconds": seconds, "params": result.params}


def record_log(output, trial_log):
    pd.DataFrame(trial_log).to_csv(output / "inner_tuning_log.csv", index=False)


def verify_reload(output):
    model_path = output / "final_pipeline.joblib"
    expected = pd.read_csv(output / "reload_reference_PRIVATE.csv", float_precision="round_trip")
    data, policy, _, _, _ = load_checkpoint(HANDOVER)
    np.testing.assert_array_equal(expected.point_id.to_numpy(), data.point_id.to_numpy())
    loaded = joblib.load(model_path)
    actual = predict_checked(loaded, data[policy["baseline"]])
    np.testing.assert_array_equal(actual, expected.prediction_tl_m2.to_numpy())
    print(json.dumps({"rows": len(actual), "bitwise_equal": True, "maximum_absolute_difference": 0.0,
                      "pipeline_sha256": sha256(model_path)}))


def run(output):
    start = perf_counter()
    timestamp = datetime.now(UTC).isoformat()
    config_path = WORK / "configs/stage5.json"
    config = json.loads(config_path.read_text())
    data, policy, roles, summary, source = load_checkpoint(HANDOVER)
    features = data[policy["baseline"]]
    y = data.unit_tl_m2.to_numpy()
    all_rows = np.arange(len(data))
    cv = SpatialCV(data, config)
    outer = cv.outer(data, roles, summary)
    audit, assignments = split_rows("approved_outer", list(outer.values()), cv, data)
    plans = {f"outer_{fold}": cv.inner(split.train) for fold, split in outer.items()}
    plans["full_refit"] = cv.inner(all_rows)
    for context, splits in plans.items():
        rows, roles = split_rows(context, splits, cv, data)
        audit.extend(rows)
        assignments.extend(roles)
    pd.DataFrame(audit).to_csv(output / "split_audit.csv", index=False)
    pd.DataFrame(assignments).to_csv(output / "split_roles_PRIVATE.csv", index=False)
    json_file(output / "search_specification.json",
              {"config": config, "reference_trials": REFERENCE, "sampled_search_space": SEARCH})
    LOG.info("Validated five approved outer splits and %d buffered inner plans", len(plans))

    oof = {arm_name(arm): np.full(len(y), np.nan) for arm in ARMS}
    oof.update({name: np.full(len(y), np.nan) for name in (ev.BASELINE, ev.SELECTOR)})
    fold_of = np.zeros(len(y), dtype=int)
    trained, trial_log, refits, choices = {}, [], [], []

    for fold, split in outer.items():
        context = f"outer_{fold}"
        LOG.info("Fold %d starting (%d train, %d test, %d excluded)", fold, len(split.train),
                 len(split.test), len(split.excluded))
        results = tune(context, features, y, plans[context], policy, config, trial_log)
        chosen = choose(results)
        trained[fold] = {}
        for arm, result in results.items():
            pipeline = make_pipeline(arm, result.params, policy, config)
            seconds = fit(pipeline, features, y, split.train)
            oof[arm_name(arm)][split.test] = predict_checked(pipeline, features.iloc[split.test])
            trained[fold][arm] = pipeline
            refits.append(model_timing(context, result, seconds))
        oof[ev.SELECTOR][split.test] = oof[arm_name(chosen.arm)][split.test]
        oof[ev.BASELINE][split.test] = np.median(y[split.train])
        fold_of[split.test] = fold
        choices.append({"outer_fold": fold, "inner_selected_arm": arm_name(chosen.arm),
                        "inner_selected_trial": chosen.index, "inner_rmse_tl_m2": chosen.rmse})
        record_log(output, trial_log)
        LOG.info("Fold %d complete. Inner selection %s, RMSE %.2f TL/m²", fold,
                 arm_name(chosen.arm), chosen.rmse)

    if not all(np.isfinite(predictions).all() for predictions in oof.values()) or not (fold_of > 0).all():
        raise ValueError("Incomplete held-out predictions.")

    LOG.info("Tuning the final refit using all rows with a separate buffered spatial partition")
    full_tuning = tune("full_refit", features, y, plans["full_refit"], policy, config, trial_log)
    selected = choose(full_tuning)
    final = make_pipeline(selected.arm, selected.params, policy, config)
    seconds = fit(final, features, y, all_rows)
    refits.append(model_timing("full_refit", selected, seconds))
    record_log(output, trial_log)
    pd.DataFrame(refits).to_csv(output / "refit_log.csv", index=False)
    pd.DataFrame(choices).to_csv(output / "nested_selection_by_fold.csv", index=False)
    pd.DataFrame([model_timing("full_refit", result, None) for result in full_tuning.values()]).drop(
        columns="fit_seconds").sort_values("inner_rmse_tl_m2").to_csv(output / "final_tuning_comparison.csv", index=False)
    LOG.info("Final refit finished for %s", arm_name(selected.arm))

    pooled, per_fold = ev.evaluate(y, fold_of, oof)
    pooled.to_csv(output / "model_comparison_pooled.csv", index=False)
    per_fold.to_csv(output / "model_comparison_by_fold.csv", index=False)
    selected_name = arm_name(selected.arm)
    qa = ev.write_errors(output, data, fold_of, y, oof, selected_name)
    ev.plot_metrics(output, pooled, per_fold, y, oof)
    LOG.info("Computing held-out explanations for %s", selected_name)
    importance, shap_verification = ev.write_shap(output, data, features, selected, outer, trained, final, policy)

    final_predictions = predict_checked(final, features)
    model_path = output / "final_pipeline.joblib"
    joblib.dump(final, model_path, compress=3)
    pd.DataFrame({"point_id": data.point_id, "prediction_tl_m2": final_predictions}).to_csv(
        output / "reload_reference_PRIVATE.csv", index=False)
    reload_process = subprocess.run(
        [sys.executable, "-m", "golbasi.stage5", "--verify-reload", str(output)],
        check=True, capture_output=True, text=True,
    )
    reload_result = json.loads(reload_process.stdout)
    json_file(output / "reload_verification.json", reload_result)
    LOG.info("Fresh-process model reload matched all %s predictions bit for bit", reload_result["rows"])

    selected_columns = columns_for(policy, selected.arm[1])
    schema = {
        "inputs": [{"name": name, "type": "category" if name in policy["categorical"] else "number",
                    "training_levels": sorted(data[name].unique().tolist())}
                   if name in policy["categorical"] else
                   {"name": name, "type": "number", "training_min": float(data[name].min()),
                    "training_max": float(data[name].max())} for name in selected_columns],
        "target": {"name": "unit_tl_m2", "unit": "TL/m²", "kind": "asking price",
                   "transform": selected.arm[2], "inverse": "exp" if selected.arm[2] == "log" else "identity"},
        "missing_numeric": "training median", "missing_categorical": "explicit imputed category before encoding",
        "unseen_categorical": "training infrequent bucket when fitted, else all zero for that field",
        "rare_minimum_count": config["rare_category_min_count"],
    }
    json_file(output / "prediction_schema.json", schema)
    metadata = {
        "trained_utc": timestamp, "platform": platform.platform(), "python": platform.python_version(),
        "packages": {name: version(name) for name in PACKAGES}, "source_sha256": source,
        "code_sha256": {p.relative_to(WORK).as_posix(): sha256(p) for p in sorted((WORK / "src/golbasi").glob("*.py"))},
        "requirements_sha256": sha256(WORK / "requirements.txt"), "config_sha256": sha256(config_path),
        "training_rows": len(data), "target_training_range_tl_m2": [float(y.min()), float(y.max())],
        "selected_arm": selected_name, "selected_predictors": selected_columns, "selected_hyperparameters": selected.params,
        "selected_trial": selected.index, "final_inner_selection_rmse_tl_m2": selected.rmse,
        "fit_seconds": seconds, "total_seconds": perf_counter() - start,
        "threads": {"model": config["model_threads"], "openblas": 1, "kmeans_openmp": 2},
        "trial_fit_count": len(trial_log), "trial_count": len(trial_log) // config["inner_folds"],
        "outer_and_deployment_refits": len(refits), "reload": reload_result, "shap": shap_verification,
        "final_prediction_range_tl_m2": [float(final_predictions.min()), float(final_predictions.max())],
        "final_negative_predictions": int((final_predictions < 0).sum()),
    }
    json_file(output / "model_metadata.json", metadata)
    write_report(output, metadata, pooled, per_fold, pd.DataFrame(audit), choices, importance, qa)
    LOG.info("Completed private Step 5 run in %.1f seconds", perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify-reload", type=Path)
    args = parser.parse_args()
    if args.verify_reload:
        verify_reload(args.verify_reload)
        return
    output = args.output.resolve()
    if not output.is_relative_to(WORK / "stage5"):
        raise ValueError("Step 5 output must be inside the private stage5 directory.")
    output.mkdir(parents=True, exist_ok=False)
    (output / "figures").mkdir()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(output / "training.log")])
    run(output)


if __name__ == "__main__":
    main()
