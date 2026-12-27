"""Render the formal Step 5 report from verified run results."""
from .evaluation import BASELINE, SELECTOR


def metric_table(frame, by_fold=False):
    header = "| Fold | Model | n | R² | RMSE | MAE | Bias | Negative |" if by_fold else (
        "| Model | n | R² | RMSE | MAE | Bias | Negative |")
    rows = [header, "|---" * (8 if by_fold else 7) + "|"]
    for row in frame.itertuples():
        fold = f"{row.fold} | " if by_fold else ""
        rows.append(f"| {fold}`{row.arm}` | {row.n} | {row.r2:.3f} | {row.rmse_tl_m2:,.2f} | "
                    f"{row.mae_tl_m2:,.2f} | {row.bias_tl_m2:,.2f} | {row.negative_predictions} |")
    return "\n".join(rows)


def write_report(output, meta, pooled, by_fold, splits, choices, importance, qa):
    selected = meta["selected_arm"]
    rows = pooled.set_index("arm")
    primary, baseline, fixed = rows.loc[SELECTOR], rows.loc[BASELINE], rows.loc[selected]
    candidates = pooled[~pooled.arm.isin({SELECTOR, BASELINE})]
    observed_best = candidates.iloc[0]
    difference = 100 * (baseline.rmse_tl_m2 - primary.rmse_tl_m2) / baseline.rmse_tl_m2
    error_change = f"{abs(difference):.1f}% {'lower' if difference >= 0 else 'higher'} RMSE than the median baseline"
    summary_folds = by_fold[by_fold.arm == SELECTOR].sort_values("fold")
    best_fold = summary_folds.loc[summary_folds.rmse_tl_m2.idxmin()]
    worst_fold = summary_folds.loc[summary_folds.rmse_tl_m2.idxmax()]
    flags = qa[(qa.arm == SELECTOR) & qa.flagged].sort_values("n", ascending=False)
    flags_list = "\n".join(
        f"- `{row.flag}`: {row.n} flagged rows, RMSE {row.rmse_tl_m2:,.2f} TL/m², "
        f"MAE {row.mae_tl_m2:,.2f} TL/m²." for row in flags.itertuples()
    )
    fold_choices = "\n".join(
        f"| {row['outer_fold']} | `{row['inner_selected_arm']}` | {row['inner_selected_trial']} | "
        f"{row['inner_rmse_tl_m2']:,.2f} |" for row in choices
    )
    top_shap = "\n".join(
        f"| `{feature}` | {row.mean_abs_shap:.5g} | {row.mean_signed_shap:.5g} |"
        for feature, row in importance.head(12).iterrows()
    )
    versions = "\n".join(f"| {package} | {value} |" for package, value in meta["packages"].items())
    split_range = splits[splits.context.str.startswith("outer_")]
    scale = meta["shap"]["scale"]
    transform = (
        "The deployed model uses the natural logarithm of unit price. Exponentiation maps its output to TL/m² "
        "without a smearing adjustment. Predictions can underestimate the arithmetic conditional mean."
        if selected.endswith("_log") else "The deployed model predicts directly in TL/m²."
    )
    negative = int(pooled.negative_predictions.sum())
    best_names = ", ".join(f"`{value}`" for value in importance.head(3).index)
    report = f"""# Step 5 | Spatial model development and evaluation

**A GIS and ML-Based Land Parcel Valuation System for Decision Support**  
CME434 Geographic Information Systems · Department of Computer Engineering · Karabük University  
Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab  
**Private working report · Gölbaşı, Ankara · Run started {meta['trained_utc']}**

## Results

The nested selection procedure scored **R² {primary.r2:.3f}, RMSE {primary.rmse_tl_m2:,.2f} TL/m² and MAE
{primary.mae_tl_m2:,.2f} TL/m²** on 289 pooled out-of-fold predictions. This is {error_change}.
The deployment pipeline is **`{selected}`**, chosen by lowest pooled validation RMSE during a separate
buffered search on the full training set and then fitted on all 289 listings. It reloaded in a new Python
process and reproduced all 289 reference predictions bit for bit.

## Data and validation

The approved Step 4 checkpoint contains 289 advertised Arsa and 151 fields. The asking-price target is
`unit_tl_m2`. All records, including two pending duplicate decisions, remained eligible for testing.
No quality flag, identifier, coordinate, cadastral field, site price, fold field or raw asking-price
field entered the predictors. The snapshot remained read-only. The 22- and 19-predictor sets and three
categorical fields follow the approved feature policy. Arsa/Tarla remains an inclusion policy for
future approved sources. The current data contains zero Tarla.

The five outer sets use the approved point roles, 5 km blocks, and a group-expanded 1 km training
exclusion buffer. Every listing has exactly one outer test prediction per arm. Each outer training
set has three inner validation folds constructed only from its eligible rows. The partition joins rows
sharing a 5 km block or related group into components and fits weighted spatial K-means to component
centres. Of 32 fixed seeds, the partition with the smallest validation-size dispersion is chosen
among partitions with at least 30 usable training and 10 validation rows per split. Ties favor fewer
excluded rows, then lower seed. Selection uses only spatial structure. The 1 km exclusion expands to
entire related groups again within each inner fold. Inner train sizes ranged from
{split_range.train_n.min()} to {split_range.train_n.max()} and the closest retained train-to-validation
distance was {split_range.min_distance_m.min():,.1f} m. Detailed memberships and distances are in
`split_roles_PRIVATE.csv` and `split_audit.csv`.

The comparison has 12 arms: Random Forest, XGBoost and LightGBM, crossed with 22/19 approved features
and raw/log targets. Each arm compares eight parameter configurations, including one declared reference
and seven deterministic samples. The search ranges, seeds, candidate parameters, inner losses and
timings are saved. Search minimizes pooled inner RMSE in TL/m². Every preprocessing fit uses only that
fit's training rows. Median numeric imputation, categorical missing-value handling and rare-category
grouping are contained in the serialized pipeline. Categorical levels occurring fewer than twice in
training share an infrequent bucket. An unseen level maps to that bucket when available, or to an
all-zero encoding for its field. `Serbest` is handled as a categorical level. No early stopping or
outer-fold label access is used in model selection.

Log arms use natural logs and are inverted with exponentiation before evaluation. No retransformation
correction is fitted. Raw-arm predictions are kept as produced to avoid post hoc score changes.
The pooled comparison contains {negative} negative predictions across all displayed rows, including
the selector where it repeats an arm's predictions. All predictions scored were finite.
{transform}

## Pooled held-out comparison

RMSE, MAE and mean signed error (prediction minus observed) are in TL/m². R² is computed against
the observed mean of the scored set. The constant baseline predicts the median of each outer
training set. Abbreviations: RF = Random Forest, XGB = XGBoost, LGBM = LightGBM.

{metric_table(pooled)}

![Pooled comparison](figures/model_comparison.png)

The nested selector chooses an arm and hyperparameters inside each outer training set. Its pooled
score evaluates the selection procedure. The selected deployment arm's fixed-arm outer benchmark
is R² {fixed.r2:.3f}, RMSE {fixed.rmse_tl_m2:,.2f}, and MAE {fixed.mae_tl_m2:,.2f}. This is a
retrospective arm summary because the deployment choice uses validation on the full dataset. The
lowest observed fixed-arm OOF RMSE was `{observed_best.arm}` ({observed_best.rmse_tl_m2:,.2f} TL/m²).
Selecting a winner from this outer scoreboard would invite selection optimism. The model trained on
all 289 has no independent test sample.

| Outer fold | Inner-selected arm | Trial | Inner RMSE (TL/m²) |
|---:|---|---:|---:|
{fold_choices}

## Performance by approved outer fold

The selector RMSE ranged from {best_fold.rmse_tl_m2:,.2f} TL/m² (fold {best_fold.fold}) to
{worst_fold.rmse_tl_m2:,.2f} TL/m² (fold {worst_fold.fold}). Fold sizes and price distributions vary.
Pooled metrics weight listings equally, and fold metrics describe performance in each held-out
region. With five spatial folds and overlapping training sets, these results do not establish
spatial independence or a precise uncertainty interval.

{metric_table(by_fold[by_fold.arm.isin({BASELINE, SELECTOR, selected})], by_fold=True)}

The [full fold comparison](model_comparison_by_fold.csv) contains all 70 scoresets.

![Fold RMSE](figures/fold_rmse.png)

## Flagged records and large errors

Sensitivity below uses the nested selector's held-out predictions. Flags can overlap and
small subsets are descriptive. The companion table includes the corresponding unflagged records,
the median baseline, and the selected fixed arm. No flagged record was removed or downweighted.

{flags_list}

Largest errors are recorded privately with point IDs, folds and quality flags.
The signed residual plot uses the same held-out predictions.

![Held-out predictions and residuals](figures/oof_residuals_PRIVATE.png)

## SHAP interpretation

Tree SHAP explains the selected arm's model on the 289 held-out feature rows with each fold's own
fitted preprocessing and trees. This is a retrospective explanation of the selected arm, using
out-of-fold predictions. One-hot contributions are summed within their original field before
computing mean absolute importance. The detailed CSV retains encoded feature contributions and a
fold-specific expected value. Encoded fields can be absent in a fold if that training set did
not observe the level. The output scale is **{scale}**. A positive attribution raises the model's
output relative to its fold baseline. Importance reports prediction associations captured by the
model. It does not establish causal or parcel-specific effects.

The largest average absolute held-out contributions came from {best_names}.

| Predictor | Mean absolute SHAP | Mean signed SHAP |
|---|---:|---:|
{top_shap}

![Held-out SHAP importance](figures/shap_oof_importance.png)

Three labeled training examples from the full-data pipeline illustrate its lower-quartile,
median and upper-quartile predictions. These examples are stored separately and provide no
held-out evidence. Maximum SHAP additivity error across outer predictions was
{meta['shap']['max_oof_additivity_error']:.6g} on the explained scale.

## Reproduction and limitations

The pinned environment runs Python {meta['python']}. Model fits use at most two configured
threads, OpenBLAS uses one, and training is CPU-only. The run recorded {meta['trial_fit_count']:,}
inner model fits across {meta['trial_count']:,} context/arm/trial combinations and
{meta['outer_and_deployment_refits']} outer/deployment refits. Measured wall time through
serialization and fresh-process reload was {meta['total_seconds']:.1f} seconds. Full-data fit
time was {meta['fit_seconds']:.2f} seconds. Model, code, source, configuration and dependency
fingerprints are recorded in `model_metadata.json`. The approved 151-column table was not
copied into the run directory. Reproduction instructions are in the working README.

| Dependency | Version |
|---|---|
{versions}

Observed listing pins are provisional, the target represents asking prices, and availability
and price ranges vary across the study area. The sample is 11 listings below the assignment minimum
and two potential duplicate exclusions await approval. Results are guidance only, not an official
appraisal. Step 6 mapping and scenario choices await user approval.

## Private artifacts

- Model comparison, split audit, tuning and refit logs, selection records, SHAP tables and evaluation figures.
- Serialized preprocessing and model pipeline, prediction schema, metadata, checksums and fresh-process reload verification.
- Record-level outer predictions, split roles, error examples and SHAP values for private reproducibility only.
"""
    (output / "STEP5_REPORT.md").write_text(report)
