"""Private evaluation tables, plots and model explanations."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from .modeling import arm_name

BASELINE = "median_baseline"
SELECTOR = "nested_selector"
FLAGS = [
    "conditional_duplicate_exclusion_pending",
    "shared_interest",
    "location_discrepancy_over_1km",
    "estimated_zoning_attribute",
    "other_listing_attribute_source",
    "log_unit_price_outlier",
    "date_order_conflict",
    "osm_boundary_uncertain_any",
]

def scores(y, predicted):
    residual = predicted - y
    return {
        "n": int(len(y)),
        "r2": float(r2_score(y, predicted)) if len(y) > 1 and np.ptp(y) > 0 else None,
        "rmse_tl_m2": float(root_mean_squared_error(y, predicted)),
        "mae_tl_m2": float(mean_absolute_error(y, predicted)),
        "bias_tl_m2": float(residual.mean()),
        "negative_predictions": int((predicted < 0).sum()),
    }


def evaluate(y, fold_of, predictions):
    pooled = pd.DataFrame([
        {"arm": name, **scores(y, predicted)} for name, predicted in predictions.items()
    ]).sort_values("rmse_tl_m2")
    per_fold = []
    for fold in sorted(set(fold_of)):
        keep = fold_of == fold
        for name, predicted in predictions.items():
            per_fold.append({"fold": fold, "arm": name, **scores(y[keep], predicted[keep])})
    return pooled, pd.DataFrame(per_fold)


def write_errors(output, data, fold_of, y, predictions, selected):
    oof = pd.DataFrame({"point_id": data.point_id, "outer_fold": fold_of, "observed_tl_m2": y})
    for name, predicted in predictions.items():
        oof[name] = predicted
    oof.to_csv(output / "oof_predictions_PRIVATE.csv", index=False)

    rows = []
    for flag in FLAGS:
        flagged = data[flag].astype(str).str.lower().isin({"1", "true"}).to_numpy()
        for yes in (True, False):
            member = flagged == yes
            for name in (selected, SELECTOR, BASELINE):
                if member.any():
                    rows.append({
                        "flag": flag, "flagged": yes, "arm": name,
                        **scores(y[member], predictions[name][member]),
                    })
    qa = pd.DataFrame(rows)
    qa.to_csv(output / "flagged_oof_sensitivity.csv", index=False)

    ranked = oof[["point_id", "outer_fold", "observed_tl_m2"]].copy()
    ranked["predicted_tl_m2"] = predictions[SELECTOR]
    ranked["residual_tl_m2"] = predictions[SELECTOR] - y
    ranked["absolute_residual_tl_m2"] = ranked.residual_tl_m2.abs()
    ranked[FLAGS] = data[FLAGS]
    ranked.nlargest(20, "absolute_residual_tl_m2").to_csv(output / "largest_errors_PRIVATE.csv", index=False)
    return qa


def explain(pipeline, frame, policy, log_target):
    transformed = pipeline[:-1].transform(frame)
    model = pipeline.named_steps["predictor"]
    if log_target:
        model = model.regressor_
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    explanation = explainer(transformed.to_numpy(), check_additivity=False)
    names = list(transformed.columns)
    values = np.asarray(explanation.values, dtype=float)
    base = np.broadcast_to(np.asarray(explanation.base_values, dtype=float).reshape(-1), (len(frame),))
    internal_prediction = model.predict(transformed)
    np.testing.assert_allclose(base + values.sum(axis=1), internal_prediction, atol=0.05 if not log_target else 1e-4, rtol=2e-5)
    assigned = pd.DataFrame(index=frame.index)
    for feature in policy["baseline"]:
        mask = [name == f"num__{feature}" or name.startswith(f"cat__{feature}__") for name in names]
        if any(mask):
            assigned[feature] = values[:, mask].sum(axis=1)
    np.testing.assert_allclose(assigned.sum(axis=1), values.sum(axis=1), atol=1e-8, rtol=1e-8)
    conversion = np.exp if log_target else lambda value: value
    np.testing.assert_allclose(conversion(base + values.sum(axis=1)), pipeline.predict(frame), atol=0.2, rtol=5e-5)
    return assigned, pd.DataFrame(values, index=frame.index, columns=names), base, float(
        np.max(np.abs((base + values.sum(axis=1)) - internal_prediction))
    )


def write_shap(output, data, frames, selected_result, outer, models, final, policy):
    log_target = selected_result.arm[2] == "log"
    scale = "natural log of TL/m²" if log_target else "TL/m²"
    grouped = []
    encoded = []
    max_error = 0.0
    for fold, split in outer.items():
        frame = frames.iloc[split.test]
        values, detailed, base, error = explain(models[fold][selected_result.arm], frame, policy, log_target)
        max_error = max(error, max_error)
        for table in (values, detailed):
            table.insert(0, "base_value", base)
            table.insert(0, "outer_fold", fold)
            table.insert(0, "point_id", data.point_id.iloc[split.test])
        grouped.append(values)
        encoded.append(detailed)
    oof = pd.concat(grouped).sort_index()
    if len(oof) != len(frames) or not oof.point_id.is_unique:
        raise ValueError("SHAP outer-fold coverage is incomplete.")
    oof.to_csv(output / "shap_oof_grouped_PRIVATE.csv", index=False)
    pd.concat(encoded).sort_index().to_csv(output / "shap_oof_encoded_PRIVATE.csv", index=False)
    attribution = oof.drop(columns=["point_id", "outer_fold", "base_value"])
    importance = pd.DataFrame({
        "mean_abs_shap": attribution.abs().mean(),
        "mean_signed_shap": attribution.mean(),
    }).sort_values("mean_abs_shap", ascending=False).rename_axis("feature")
    importance.to_csv(output / "shap_importance.csv")

    ordering = np.argsort(final.predict(frames), kind="stable")
    indices = ordering[[len(ordering) // 4, len(ordering) // 2, 3 * len(ordering) // 4]]
    example_frames = frames.iloc[indices]
    examples, _, base, final_error = explain(final, example_frames, policy, log_target)
    examples.insert(0, "prediction_tl_m2", final.predict(example_frames))
    examples.insert(0, "base_value", base)
    examples.insert(0, "point_id", data.point_id.iloc[indices])
    examples.insert(0, "sample", ["lower_quartile_prediction", "median_prediction", "upper_quartile_prediction"])
    examples.to_csv(output / "shap_final_training_examples_PRIVATE.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5.4), layout="constrained")
    plot = importance.head(12).iloc[::-1]
    ax.barh(plot.index, plot.mean_abs_shap, color="#14786e")
    ax.set(xlabel=f"Mean absolute grouped SHAP ({scale})",
           title=f"Held-out explanations · {arm_name(selected_result.arm)}")
    ax.spines[["right", "top"]].set_visible(False)
    save(fig, output / "figures/shap_oof_importance.png")
    return importance, {"scale": scale, "oof_rows": len(oof), "training_examples": len(examples),
                        "max_oof_additivity_error": max_error, "max_final_additivity_error": final_error}


def save(fig, destination):
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def plot_metrics(output: Path, pooled, per_fold, y, predictions):
    labels = {BASELINE: "Median baseline", SELECTOR: "Nested selector"}
    colors = {BASELINE: "#8b766f", SELECTOR: "#c0771b"}
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    ordered = pooled.iloc[::-1]
    ax.barh([labels.get(name, name) for name in ordered.arm], ordered.rmse_tl_m2,
            color=[colors.get(name, "#276b80") for name in ordered.arm])
    ax.set(xlabel="Pooled held-out RMSE (TL/m²)", title="Five-fold spatial model comparison")
    ax.spines[["right", "top"]].set_visible(False)
    save(fig, output / "figures/model_comparison.png")

    section = per_fold[per_fold.arm.isin([BASELINE, SELECTOR])]
    fig, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
    for name, values in section.groupby("arm", sort=False):
        ax.plot(values.fold, values.rmse_tl_m2, "o-", label=labels[name], color=colors[name])
    ax.set(xlabel="Approved spatial test fold", ylabel="RMSE (TL/m²)", xticks=range(1, 6),
           title="Performance varies across held-out regions")
    ax.legend(frameon=False)
    ax.spines[["right", "top"]].set_visible(False)
    save(fig, output / "figures/fold_rmse.png")

    pred = predictions[SELECTOR]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    left.scatter(y, pred, s=14, alpha=0.5, color="#276b80")
    limits = [float(min(y.min(), pred.min())), float(max(y.max(), pred.max()))]
    left.plot(limits, limits, color="#9a6f49", linestyle="--", linewidth=1)
    left.set(xlabel="Observed asking price (TL/m²)", ylabel="Predicted asking price (TL/m²)",
             title="Held-out observations")
    right.scatter(pred, pred - y, s=14, alpha=0.5, color="#14786e")
    right.axhline(0, color="#9a6f49", linestyle="--", linewidth=1)
    right.set(xlabel="Predicted asking price (TL/m²)", ylabel="Prediction minus observed (TL/m²)", title="Residuals")
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
    save(fig, output / "figures/oof_residuals_PRIVATE.png")
