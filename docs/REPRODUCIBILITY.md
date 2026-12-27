# Reproducibility commands

Run from the public staging repository after activating the pinned Python environment. Keep all output paths external. These commands distinguish three validation paths.

## Public source and synthetic fixtures

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements-notebooks.txt
python -m pip check
./run-local.sh -m pytest -q
./run-local.sh tests/execute_notebooks.py --output /tmp/golbasi-notebook-results
```

The notebooks read verified aggregate evidence. The displayed arithmetic and split examples explicitly use synthetic fixtures. The last notebook skips live prediction until an authorized pack is provided. Supply a fresh output path each time.

## Public-mode application with approved local assets

```sh
export GOLBASI_ASSETS="/absolute/path/to/authorized-runtime-pack"
./run-local.sh -m webgis.gateway --port 8778 --assets "$GOLBASI_ASSETS" --runtime /tmp/golbasi-ui-state
```

In a second terminal with the same environment, install browser binaries once if needed. Alternatively, pass `--chrome` to use an existing Chromium-based executable.

```sh
python -m playwright install chromium
./run-local.sh tests/browser_acceptance.py --base http://127.0.0.1:8778 --output /tmp/golbasi-browser-results
./run-local.sh tests/execute_notebooks.py --output /tmp/golbasi-asset-notebook-results
```

Local owners with the authorized handover may build a local pack with `python3 "$HANDOVER/work/stage8/prepare_runtime_bundle.py" /tmp/golbasi-local-pack`. The helper remains in the private academic workspace. Match all source fingerprints. See [the data access policy](DATA_ACCESS.md). Do not distribute authorization to fetch the archive through code, container layers or screenshots.

## Exact authorized scientific reproduction

The authorized handover bundle requires separate access, including original evidence needed for full cross-checks. Use an external clone of the scientific workspace with the rules and original inputs retained, including the specified directory name for the inventory. From the activated repo environment:

```sh
export HANDOVER="/absolute/path/to/authorized/Codex_Golbasi_Handover"
export GOLBASI_SCIENTIFIC_WORK="/tmp/golbasi-science-01/Codex_Golbasi_Handover/work"
./run-local.sh science/create_authorized_workspace.py --handover "$HANDOVER" --destination "$(dirname "$GOLBASI_SCIENTIFIC_WORK")"
./run-local.sh "$GOLBASI_SCIENTIFIC_WORK/../preflight_handover.py"
./run-local.sh -m golbasi.stage5 --verify-reload "$GOLBASI_SCIENTIFIC_WORK/stage5/step5-run-01"
```

To reproduce the fit, folds, evaluation and SHAP using the canonical implementation for exact code-hash comparison, enter the authorized copy below. On macOS activate the same OpenMP path set by the runner, or use the environment's verified system libomp. On Linux install libgomp before inference. The pinned Linux application uses the corresponding CPU-only XGBoost wheel. The scientific rerun verified in this release uses the macOS wheel. Linux parity remains a separate verification. [XGBoost CPU wheel](https://pypi.org/project/xgboost-cpu/3.5.0/)

```sh
(
  cd "$GOLBASI_SCIENTIFIC_WORK"
  export PYTHONPATH="$GOLBASI_SCIENTIFIC_WORK/src"
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
  if [ "$(uname -s)" = Darwin ]; then
    export DYLD_LIBRARY_PATH="$(python -c 'import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec("sklearn").origin).parent/".dylibs")')"
  fi
  python -m golbasi.stage5 --output "$GOLBASI_SCIENTIFIC_WORK/stage5/independent-run"
  python "$GOLBASI_SCIENTIFIC_WORK/reproducibility/verify_reproduction.py" --rerun "$GOLBASI_SCIENTIFIC_WORK/stage5/independent-run"
)
```

If the canonical verifier reports a byte difference in the final tuning table, preserve that result and use the documented numeric check for the table while keeping discrete fields, held-out SHAP and final prediction references exact.

```sh
./run-local.sh science/compare_training_rerun.py --work "$GOLBASI_SCIENTIFIC_WORK" --rerun "$GOLBASI_SCIENTIFIC_WORK/stage5/independent-run"
```

Rerun Step 6 against the read-only approved model in a new directory:

```sh
./run-local.sh science/check_readiness.py --output "$GOLBASI_SCIENTIFIC_WORK/stage6/readiness-new"
./run-local.sh science/run_mapping.py --output "$GOLBASI_SCIENTIFIC_WORK/stage6/mapping-new"
./run-local.sh science/finalize_mapping.py --run "$GOLBASI_SCIENTIFIC_WORK/stage6/mapping-new"
```

Run separately authorized upstream feature integration if the approved point/raster handover is available:

```sh
./run-local.sh science/integrate_features.py --inputs "$HANDOVER/approved_snapshot/inputs" --output /tmp/golbasi-features-new
./run-local.sh science/prepare_spatial_dataset.py \
  "$HANDOVER/approved_snapshot/stage3/integration/Golbasi_Enriched_Features_PRIVATE.csv" \
  "$HANDOVER/approved_snapshot/inputs/golbasi_boundary.geojson" \
  "$HANDOVER/approved_snapshot/stage4/feature_selection_policy.json" \
  /tmp/golbasi-spatial-new
```

Upstream regenerations are separate evidence. Retain the approved fold roles when training. The Step 5 verification checks model metadata and numeric tolerances, while mapping validation checks alignment, support classes, valid pixels, scenario indexes and point parity. Float rounding, native library builds and timings can vary by platform. Figures and retained aggregations do not substitute for a complete authorized scientific run.
