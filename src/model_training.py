"""Model training pipeline for RetailVision (Linear Regression, Random Forest, Gradient Boosting)."""

from pathlib import Path
from typing import Optional
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from src.feature_engineering import FEATURE_COLUMNS, TARGET_COLUMN

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"

CATEGORICAL_COLS = ["Product_ID", "Store_ID", "Product_Category", "Festival_Type"]
NUMERICAL_COLS = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLS]

RANDOM_STATE = 42
MAX_TREE_TRAIN_ROWS = 200_000


def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset chronologically by wm_yr_wk into 70% train, 15% val, 15% test."""
    weeks = np.sort(df["wm_yr_wk"].unique())
    n_weeks = len(weeks)
    train_end = int(n_weeks * 0.70)
    val_end = int(n_weeks * 0.85)

    train_weeks = set(weeks[:train_end])
    val_weeks = set(weeks[train_end:val_end])
    test_weeks = set(weeks[val_end:])

    train_df = df[df["wm_yr_wk"].isin(train_weeks)].reset_index(drop=True)
    val_df = df[df["wm_yr_wk"].isin(val_weeks)].reset_index(drop=True)
    test_df = df[df["wm_yr_wk"].isin(test_weeks)].reset_index(drop=True)
    return train_df, val_df, test_df


def build_preprocessor() -> ColumnTransformer:
    """Create leakage-free ColumnTransformer fit only on training data."""
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL_COLS,
            ),
            ("num", StandardScaler(), NUMERICAL_COLS),
        ]
    )


def train_all_models(features_path: Optional[Path] = None) -> dict:
    """Train Linear Regression, Random Forest, and Gradient Boosting, tune on val, evaluate on test."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    in_path = features_path or (PROCESSED_DIR / "weekly_features.parquet")
    if not in_path.exists():
        raise FileNotFoundError(f"Featured dataset not found at '{in_path}'. Run src.feature_engineering first.")

    print("Loading featured dataset...")
    df = pd.read_parquet(in_path)
    train_df, val_df, test_df = chronological_split(df)

    X_train_full = train_df[FEATURE_COLUMNS]
    y_train_full = train_df[TARGET_COLUMN].to_numpy()
    X_val = val_df[FEATURE_COLUMNS]
    y_val = val_df[TARGET_COLUMN].to_numpy()
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN].to_numpy()

    # Deterministic subsample for tree-based models to keep CPU training practical
    if len(train_df) > MAX_TREE_TRAIN_ROWS:
        train_sample = train_df.sample(n=MAX_TREE_TRAIN_ROWS, random_state=RANDOM_STATE)
        X_train_tree = train_sample[FEATURE_COLUMNS]
        y_train_tree = train_sample[TARGET_COLUMN].to_numpy()
    else:
        X_train_tree = X_train_full
        y_train_tree = y_train_full

    # 1. Linear Regression (trained on full training set)
    print("Training Linear Regression...")
    lr_pipe = Pipeline([("prep", build_preprocessor()), ("model", LinearRegression())])
    lr_pipe.fit(X_train_full, y_train_full)
    joblib.dump(lr_pipe, MODELS_DIR / "linear_regression.pkl")

    # 2. Random Forest (tuned on validation set)
    print("Training & tuning Random Forest...")
    best_rf_pipe = None
    best_rf_val_mae = float("inf")
    best_rf_params = {}
    for max_depth in [10, 14]:
        pipe = Pipeline([
            ("prep", build_preprocessor()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=60,
                    max_depth=max_depth,
                    min_samples_leaf=5,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ])
        pipe.fit(X_train_tree, y_train_tree)
        val_pred = pipe.predict(X_val)
        val_mae = mean_absolute_error(y_val, val_pred)
        if val_mae < best_rf_val_mae:
            best_rf_val_mae = val_mae
            best_rf_pipe = pipe
            best_rf_params = {"n_estimators": 60, "max_depth": max_depth, "min_samples_leaf": 5}
    joblib.dump(best_rf_pipe, MODELS_DIR / "random_forest.pkl")

    # 3. Gradient Boosting (tuned on validation set)
    print("Training & tuning Gradient Boosting...")
    best_gb_pipe = None
    best_gb_val_mae = float("inf")
    best_gb_params = {}
    for lr in [0.05, 0.1]:
        pipe = Pipeline([
            ("prep", build_preprocessor()),
            (
                "model",
                GradientBoostingRegressor(
                    n_estimators=100,
                    learning_rate=lr,
                    max_depth=5,
                    random_state=RANDOM_STATE,
                ),
            ),
        ])
        pipe.fit(X_train_tree, y_train_tree)
        val_pred = pipe.predict(X_val)
        val_mae = mean_absolute_error(y_val, val_pred)
        if val_mae < best_gb_val_mae:
            best_gb_val_mae = val_mae
            best_gb_pipe = pipe
            best_gb_params = {"n_estimators": 100, "learning_rate": lr, "max_depth": 5}
    joblib.dump(best_gb_pipe, MODELS_DIR / "gradient_boosting.pkl")

    # Evaluate all 3 models on untouched test set
    models = {
        "Linear Regression": lr_pipe,
        "Random Forest": best_rf_pipe,
        "Gradient Boosting": best_gb_pipe,
    }
    results = {}
    test_preds = {}
    for name, pipe in models.items():
        preds = np.clip(pipe.predict(X_test), 0, None)
        test_preds[name] = preds
        results[name] = {
            "test_mae": round(float(mean_absolute_error(y_test, preds)), 4),
            "test_rmse": round(float(root_mean_squared_error(y_test, preds)), 4),
        }

    best_model_name = min(results, key=lambda k: results[k]["test_mae"])
    joblib.dump(models[best_model_name], MODELS_DIR / "best_model.pkl")

    metadata = {
        "train_rows_full": int(len(train_df)),
        "train_rows_tree": int(len(X_train_tree)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "best_model": best_model_name,
        "rf_params": best_rf_params,
        "gb_params": best_gb_params,
        "results": results,
        "university_benchmarks": {
            "Linear Regression": {"mae": 125, "rmse": 190},
            "Random Forest": {"mae": 82, "rmse": 130},
            "Gradient Boosting": {"mae": 65, "rmse": 105},
        },
    }
    with open(ARTIFACTS_DIR / "model_metrics.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Save sample of test predictions for evaluation plots
    sample_idx = np.random.default_rng(RANDOM_STATE).choice(len(y_test), size=min(10000, len(y_test)), replace=False)
    eval_sample = pd.DataFrame({
        "actual": y_test[sample_idx],
        "Linear Regression": test_preds["Linear Regression"][sample_idx],
        "Random Forest": test_preds["Random Forest"][sample_idx],
        "Gradient Boosting": test_preds["Gradient Boosting"][sample_idx],
    })
    eval_sample.to_parquet(ARTIFACTS_DIR / "test_predictions_sample.parquet", index=False)

    print("Training & evaluation complete:", json.dumps(results, indent=2))
    print(f"Best model: {best_model_name}")
    return metadata


if __name__ == "__main__":
    train_all_models()
