"""
train_model.py
Trains multiple ML models, selects the best, tunes hyperparameters,
computes SHAP importance, and exports pipeline.joblib + metadata.json.
Run this whenever the dataset or config changes.
"""

import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder
from sklearn.tree import DecisionTreeRegressor

from config import DATASET_CONFIG as cfg

MODEL_REGISTRY = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=1.0),
    "DecisionTree": DecisionTreeRegressor(random_state=42),
    "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
    "XGBoost": xgb.XGBRegressor(n_estimators=200, random_state=42, verbosity=0),
}

PARAM_GRIDS = {
    "RandomForest": {
        "model__n_estimators": [100, 200, 300, 500],
        "model__max_depth": [None, 10, 20, 30],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    },
    "GradientBoosting": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [3, 5, 7, 10],
        "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "model__subsample": [0.8, 0.9, 1.0],
    },
    "XGBoost": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [3, 5, 7, 10],
        "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "model__subsample": [0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 1.0],
    },
    "DecisionTree": {
        "model__max_depth": [None, 5, 10, 15, 20, 30],
        "model__min_samples_split": [2, 5, 10, 20],
        "model__min_samples_leaf": [1, 2, 4, 8],
    },
    "Ridge": {
        "model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
    },
    "Lasso": {
        "model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
    },
}


def main():
    # ── 1. Load and clean ────────────────────────────────────────────
    if not os.path.exists(cfg["file_path"]):
        print(f"ERROR: Dataset not found at '{cfg['file_path']}'.")
        print("Run 'python generate_sample_data.py' first.")
        sys.exit(1)

    df = pd.read_csv(cfg["file_path"])
    print(f"Loaded {len(df)} rows from {cfg['file_path']}")

    # Drop unwanted columns (ignore if they don't exist)
    drop_cols = [c for c in cfg["drop_columns"] if c in df.columns]
    df.drop(columns=drop_cols, inplace=True)

    # Feature lists
    numeric_cols = list(cfg["numeric_features"].keys())
    boolean_cols = list(cfg.get("boolean_features", {}).keys())
    categorical_cols = list(cfg["categorical_features"].keys())
    target_encoded_cols = list(cfg.get("target_encoded_features", {}).keys())
    target = cfg["target_column"]

    # Convert booleans to int
    for col in boolean_cols:
        if col in df.columns:
            df[col] = df[col].astype(int)

    all_feature_cols = numeric_cols + boolean_cols + categorical_cols + target_encoded_cols

    # Verify all expected columns exist
    missing = [c for c in all_feature_cols + [target] if c not in df.columns]
    if missing:
        print(f"ERROR: Missing columns in dataset: {missing}")
        print(f"Available columns: {list(df.columns)}")
        sys.exit(1)

    # Drop rows with nulls
    df.dropna(subset=all_feature_cols + [target], inplace=True)
    print(f"After cleaning: {len(df)} rows")

    X = df[all_feature_cols]
    y = df[target]

    # ── 2. Build preprocessor ────────────────────────────────────────
    transformers = [
        ("num", "passthrough", numeric_cols + boolean_cols),
        (
            "cat",
            OneHotEncoder(drop="first", sparse_output=False, handle_unknown="infrequent_if_exist"),
            categorical_cols,
        ),
    ]
    if target_encoded_cols:
        transformers.append(
            ("target_enc", TargetEncoder(smooth="auto"), target_encoded_cols)
        )

    preprocessor = ColumnTransformer(transformers=transformers)

    # ── 3. Train/test split ──────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["test_size"], random_state=cfg["random_state"]
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # ── 4. Multi-model training ──────────────────────────────────────
    print("\n--- Model Comparison ---")
    results = []
    pipelines = {}

    for name in cfg.get("models_to_compare", ["RandomForest"]):
        if name not in MODEL_REGISTRY:
            print(f"  Skipping unknown model: {name}")
            continue

        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("model", MODEL_REGISTRY[name]),
        ])

        start_time = time.time()
        pipe.fit(X_train, y_train)
        train_time = round(time.time() - start_time, 2)

        y_pred = pipe.predict(X_test)

        r2 = round(r2_score(y_test, y_pred), 4)
        mae = round(mean_absolute_error(y_test, y_pred), 2)
        mse = round(mean_squared_error(y_test, y_pred), 2)
        rmse = round(mse ** 0.5, 2)

        # Cross-validation
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=3, scoring="r2")
        cv_mean = round(cv_scores.mean(), 4)
        cv_std = round(cv_scores.std(), 4)

        results.append({
            "name": name,
            "r2": r2,
            "mae": mae,
            "mse": mse,
            "rmse": rmse,
            "cv_mean": cv_mean,
            "cv_std": cv_std,
            "training_time": train_time,
        })
        pipelines[name] = pipe

        print(f"  {name}: R2={r2}, MAE={mae:,.0f}, RMSE={rmse:,.0f}, CV={cv_mean}+/-{cv_std} ({train_time}s)")

    # ── 5. Select best model ─────────────────────────────────────────
    best_result = max(results, key=lambda r: r["r2"])
    best_name = best_result["name"]
    best_pipeline = pipelines[best_name]
    print(f"\nBest model: {best_name} (R2={best_result['r2']})")

    # ── 6. Hyperparameter tuning ─────────────────────────────────────
    tuning_cfg = cfg.get("hyperparameter_tuning", {})
    if tuning_cfg.get("enabled") and best_name in PARAM_GRIDS:
        print(f"\nTuning {best_name} with {tuning_cfg['method']}...")

        search = RandomizedSearchCV(
            best_pipeline,
            PARAM_GRIDS[best_name],
            n_iter=tuning_cfg.get("n_iter", 50),
            cv=tuning_cfg.get("cv_folds", 5),
            scoring="r2",
            random_state=42,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)

        tuned_pipeline = search.best_estimator_
        y_pred_tuned = tuned_pipeline.predict(X_test)
        tuned_r2 = round(r2_score(y_test, y_pred_tuned), 4)

        if tuned_r2 >= best_result["r2"]:
            best_pipeline = tuned_pipeline
            best_result["r2"] = tuned_r2
            best_result["mae"] = round(mean_absolute_error(y_test, y_pred_tuned), 2)
            best_result["mse"] = round(mean_squared_error(y_test, y_pred_tuned), 2)
            best_result["rmse"] = round(best_result["mse"] ** 0.5, 2)
            best_result["tuned"] = True
            best_result["best_params"] = {k: str(v) for k, v in search.best_params_.items()}
            print(f"  Tuned R2: {tuned_r2} (improved)")
        else:
            print(f"  Tuning did not improve (tuned={tuned_r2} vs original={best_result['r2']})")

    # ── 7. Compute residual std for price range ──────────────────────
    cv_preds = cross_val_predict(best_pipeline, X_train, y_train, cv=3)
    residuals = y_train.values - cv_preds
    residual_std = float(np.std(residuals))

    # ── 8. SHAP global feature importance ────────────────────────────
    print("\nComputing SHAP importance...")
    shap_importance = {}
    shap_explainer = None
    try:
        model_obj = best_pipeline.named_steps["model"]
        X_test_transformed = best_pipeline.named_steps["preprocessor"].transform(X_test)

        if hasattr(model_obj, "feature_importances_"):
            shap_explainer = shap.TreeExplainer(model_obj)
        else:
            bg = shap.sample(pd.DataFrame(X_test_transformed), min(100, len(X_test_transformed)))
            shap_explainer = shap.LinearExplainer(model_obj, bg)

        shap_values = shap_explainer.shap_values(X_test_transformed)

        feature_names = best_pipeline.named_steps["preprocessor"].get_feature_names_out()
        mean_abs_shap = np.abs(shap_values).mean(axis=0)

        # Group one-hot features back to parent columns
        grouped_shap = {}
        for fname, sval in zip(feature_names, mean_abs_shap):
            parts = fname.split("__", 1)
            feature = parts[1] if len(parts) > 1 else parts[0]
            parent = feature
            for cat_col in categorical_cols + target_encoded_cols:
                if feature.startswith(cat_col):
                    parent = cat_col
                    break
            grouped_shap[parent] = grouped_shap.get(parent, 0) + float(sval)

        total = sum(grouped_shap.values())
        if total > 0:
            shap_importance = {
                k: round(v / total, 4)
                for k, v in sorted(grouped_shap.items(), key=lambda x: x[1], reverse=True)
            }
        print("  SHAP importance computed successfully")
    except Exception as e:
        print(f"  SHAP warning: {e}")

    # ── 9. Build metadata ────────────────────────────────────────────
    metadata = {
        "numeric_features": [],
        "boolean_features": [],
        "categorical_features": [],
        "target_encoded_features": [],
        "target_column": target,
        "best_model": best_name,
        "model_comparison": results,
        "metrics": {
            "r2_score": best_result["r2"],
            "mae": best_result["mae"],
            "mse": best_result.get("mse", 0),
            "rmse": best_result.get("rmse", 0),
            "cv_mean": best_result.get("cv_mean", 0),
            "cv_std": best_result.get("cv_std", 0),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "tuned": best_result.get("tuned", False),
            "best_params": best_result.get("best_params", {}),
            "residual_std": round(residual_std, 2),
        },
        "feature_importance": {},
        "shap_importance": shap_importance,
        "chart_data": {},
    }

    # Numeric feature ranges
    for col in numeric_cols:
        col_data = df[col]
        is_int = col_data.dtype in ("int64", "int32")
        metadata["numeric_features"].append({
            "name": col,
            "label": cfg["numeric_features"][col],
            "min": int(col_data.min()) if is_int else round(float(col_data.min()), 1),
            "max": int(col_data.max()) if is_int else round(float(col_data.max()), 1),
            "step": 1 if is_int else 0.1,
        })

    # Boolean feature metadata
    for col in boolean_cols:
        label = cfg.get("boolean_features", {}).get(col, col)
        metadata["boolean_features"].append({
            "name": col,
            "label": label,
            "options": [{"value": 0, "label": "No"}, {"value": 1, "label": "Yes"}],
        })

    # Categorical feature options
    for col in categorical_cols:
        metadata["categorical_features"].append({
            "name": col,
            "label": cfg["categorical_features"][col],
            "options": sorted(df[col].unique().tolist()),
        })

    # Target-encoded feature options
    for col in target_encoded_cols:
        label = cfg.get("target_encoded_features", {}).get(col, col)
        metadata["target_encoded_features"].append({
            "name": col,
            "label": label,
            "options": sorted(df[col].unique().tolist()),
        })

    # Brand-to-model mapping for cascading dropdown
    if "brand" in df.columns and "model" in df.columns:
        metadata["brand_models"] = {
            brand: sorted(df[df["brand"] == brand]["model"].unique().tolist())
            for brand in sorted(df["brand"].unique())
        }

    # Feature importance (tree-based) — group one-hot features back
    try:
        ohe_names = best_pipeline.named_steps["preprocessor"].get_feature_names_out()
        raw_importances = best_pipeline.named_steps["model"].feature_importances_
        grouped = {}
        for name, imp in zip(ohe_names, raw_importances):
            parts = name.split("__", 1)
            feature = parts[1] if len(parts) > 1 else parts[0]
            parent = feature
            for cat_col in categorical_cols + target_encoded_cols:
                if feature.startswith(cat_col):
                    parent = cat_col
                    break
            grouped[parent] = grouped.get(parent, 0) + imp
        metadata["feature_importance"] = {
            k: round(float(v), 4)
            for k, v in sorted(grouped.items(), key=lambda x: x[1], reverse=True)
        }
    except AttributeError:
        metadata["feature_importance"] = shap_importance

    # ── 10. Chart aggregations ───────────────────────────────────────
    chart_data = {}

    # Average price by each categorical feature
    for col in categorical_cols:
        agg = df.groupby(col)[target].mean().round(0).astype(int).to_dict()
        chart_data[f"avg_price_by_{col}"] = dict(sorted(agg.items()))

    # Average price by vehicle age
    if "vehicle_age" in numeric_cols:
        age_agg = df.groupby("vehicle_age")[target].mean().round(0).astype(int).to_dict()
        chart_data["price_by_age"] = {str(k): v for k, v in sorted(age_agg.items())}

    # Average price by brand (sorted by price desc)
    if "brand" in df.columns:
        brand_agg = df.groupby("brand")[target].mean().round(0).astype(int).to_dict()
        chart_data["avg_price_by_brand"] = dict(
            sorted(brand_agg.items(), key=lambda x: x[1], reverse=True)
        )

    # KM vs Price scatter (sample 200 points)
    sample_df = df.sample(min(200, len(df)), random_state=42)
    chart_data["km_vs_price"] = {
        "km": sample_df["km_driven"].tolist(),
        "price": sample_df[target].tolist(),
    }

    # Seller type breakdown count
    if "seller_type" in df.columns:
        seller_counts = df["seller_type"].value_counts().to_dict()
        chart_data["seller_type_breakdown"] = dict(sorted(seller_counts.items()))

    # Price distribution buckets (histogram)
    price_min, price_max = int(y.min()), int(y.max())
    bucket_size = max((price_max - price_min) // 10, 1)
    bins = list(range(price_min, price_max + bucket_size, bucket_size))
    counts, edges = np.histogram(y, bins=bins)
    chart_data["price_distribution"] = {
        "labels": [f"{int(edges[i]):,}-{int(edges[i+1]):,}" for i in range(len(counts))],
        "counts": counts.tolist(),
    }

    metadata["chart_data"] = chart_data

    # ── 11. Save ─────────────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_pipeline, "models/pipeline.joblib")

    with open("models/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    if shap_explainer is not None:
        try:
            joblib.dump(shap_explainer, "models/shap_explainer.joblib")
            print("  Saved: models/shap_explainer.joblib")
        except Exception as e:
            print(f"  Could not save SHAP explainer: {e}")

    print(f"\nSaved best model ({best_name}):")
    print("  models/pipeline.joblib")
    print("  models/metadata.json")
    print("\nDone! You can now run: python app.py")


if __name__ == "__main__":
    main()
