"""Train-only preprocessing, reproducible model search and inference pipeline."""
import itertools
import re
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

METHODS = ("RF", "XGB", "LGBM")
ARMS = tuple(itertools.product(METHODS, ("22", "19"), ("raw", "log")))
# CPU-only fixed search spaces. Trial zero is a recorded reference configuration.
REFERENCE = {
    "RF": {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "max_features": 0.8},
    "XGB": {"n_estimators": 160, "max_depth": 3, "learning_rate": 0.06, "min_child_weight": 3,
            "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 3.0},
    "LGBM": {"n_estimators": 160, "num_leaves": 15, "learning_rate": 0.06, "min_child_samples": 12,
             "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 3.0},
}
SEARCH = {
    "RF": {"n_estimators": [120, 200, 320], "max_depth": [5, 9, None],
           "min_samples_leaf": [1, 2, 4, 8], "max_features": [0.5, 0.8, 1.0]},
    "XGB": {"n_estimators": [90, 160, 260], "max_depth": [2, 3, 5], "learning_rate": [0.03, 0.06, 0.12],
            "min_child_weight": [1, 3, 7], "subsample": [0.72, 0.85, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0], "reg_lambda": [1.0, 3.0, 10.0]},
    "LGBM": {"n_estimators": [90, 160, 260], "num_leaves": [7, 15, 25],
             "learning_rate": [0.03, 0.06, 0.12], "min_child_samples": [6, 12, 24],
             "subsample": [0.72, 0.85, 1.0], "colsample_bytree": [0.7, 0.85, 1.0],
             "reg_lambda": [1.0, 3.0, 10.0]},
}


class FeatureSchema(TransformerMixin, BaseEstimator):
    """Select and normalize approved covariates from a named input table."""
    def __init__(self, numeric, categorical):
        self.numeric = numeric
        self.categorical = categorical

    def fit(self, X, y=None):
        self.transform(X)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
            raise ValueError("Prediction requires a DataFrame with unique column names.")
        columns = list(self.numeric) + list(self.categorical)
        if missing := set(columns) - set(X.columns):
            raise ValueError(f"Missing approved feature columns: {sorted(missing)}")
        clean = X.loc[:, columns].copy()
        for name in self.numeric:
            clean[name] = pd.to_numeric(clean[name], errors="raise").astype(float)
            if np.isinf(clean[name]).any():
                raise ValueError(f"Infinite predictor: {name}")
        for name in self.categorical:
            values = clean[name].astype("string").str.strip()
            clean[name] = values.mask(values.eq("")).astype(object).where(values.notna() & values.ne(""), np.nan)
        return clean


def encoded_name(feature, category):
    # A letter/digit encoding preserves uniqueness and LightGBM-safe column names.
    return feature + "__" + re.sub(r"[^\w]|_", lambda match: f"_{ord(match[0]):x}_", str(category))


def columns_for(policy, feature_count):
    return policy["baseline" if feature_count == "22" else "prespecified_reduced_sensitivity"]


def make_pipeline(arm, params, policy, config):
    method, count, target = arm
    columns = columns_for(policy, count)
    numeric = tuple(c for c in columns if c in policy["numeric"])
    categorical = tuple(c for c in columns if c in policy["categorical"])
    schema = FeatureSchema(numeric, categorical)
    preprocessing = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", keep_empty_features=True), list(numeric)),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True)),
            ("encode", OneHotEncoder(
                handle_unknown="infrequent_if_exist", min_frequency=config["rare_category_min_count"],
                sparse_output=False, feature_name_combiner=encoded_name,
            )),
        ]), list(categorical)),
    ]).set_output(transform="pandas")
    common = {"random_state": config["seed"], "n_jobs": config["model_threads"]}
    if method == "RF":
        estimator = RandomForestRegressor(**common, **params)
    elif method == "XGB":
        estimator = XGBRegressor(objective="reg:squarederror", tree_method="hist", device="cpu", **common, **params)
    else:
        estimator = LGBMRegressor(
            objective="regression", device_type="cpu", deterministic=True, force_col_wise=True,
            subsample_freq=1, verbosity=-1, **common, **params,
        )
    if target == "log":
        estimator = TransformedTargetRegressor(regressor=estimator, func=np.log, inverse_func=np.exp)
    return Pipeline([("schema", schema), ("preprocessing", preprocessing), ("predictor", estimator)])


def search_trials(method, config):
    reference = REFERENCE[method]
    candidates = ParameterSampler(SEARCH[method], n_iter=config["trials_per_arm"], random_state=config["seed"])
    sampled = [params for params in candidates if params != reference]
    return [reference, *sampled[:config["trials_per_arm"] - 1]]


@dataclass(frozen=True)
class TrialResult:
    arm: tuple
    index: int
    params: dict
    rmse: float


def predict_checked(pipeline, features):
    predictions = pipeline.predict(features)
    if not np.isfinite(predictions).all():
        raise ValueError("Model returned a nonfinite prediction.")
    return predictions


def tune(context, features, y, splits, policy, config, log):
    results = {}
    for arm in ARMS:
        best = None
        for trial, params in enumerate(search_trials(arm[0], config)):
            sse, n = 0.0, 0
            for inner_fold, split in enumerate(splits, 1):
                started = perf_counter()
                pipeline = make_pipeline(arm, params, policy, config)
                pipeline.fit(features.iloc[split.train], y[split.train])
                predicted = predict_checked(pipeline, features.iloc[split.test])
                squared = float(np.sum((predicted - y[split.test]) ** 2))
                sse += squared
                n += len(split.test)
                log.append({
                    "context": context, "arm": arm_name(arm), "trial": trial, "params": params,
                    "inner_fold": inner_fold, "train_n": len(split.train), "validation_n": len(split.test),
                    "excluded_n": len(split.excluded), "sse_tl_m2_squared": squared,
                    "inner_fold_rmse_tl_m2": float(np.sqrt(squared / len(split.test))),
                    "negative_predictions": int((predicted < 0).sum()), "seconds": perf_counter() - started,
                })
            trial_result = TrialResult(arm, trial, params, float(np.sqrt(sse / n)))
            for row in log[-len(splits):]:
                row["pooled_inner_rmse_tl_m2"] = trial_result.rmse
            if best is None or (trial_result.rmse, trial) < (best.rmse, best.index):
                best = trial_result
        results[arm] = best
    return results


def arm_name(arm):
    return "_".join(arm)


def choose(results):
    return min(results.values(), key=lambda result: (result.rmse, ARMS.index(result.arm)))
