"""Model evaluation and visualization utilities for RetailVision."""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.feature_engineering import FEATURE_COLUMNS

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def generate_evaluation_plots() -> None:
    """Generate actual vs predicted, residual distribution, error comparison, and feature importance plots."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = ARTIFACTS_DIR / "model_metrics.json"
    sample_path = ARTIFACTS_DIR / "test_predictions_sample.parquet"

    if not metrics_path.exists() or not sample_path.exists():
        raise FileNotFoundError("Model metrics or test prediction sample not found. Run src.model_training first.")

    with open(metrics_path) as f:
        metrics = json.load(f)
    sample = pd.read_parquet(sample_path)

    sns.set_theme(style="whitegrid")
    model_names = ["Linear Regression", "Random Forest", "Gradient Boosting"]

    # 1. MAE & RMSE Comparison
    comp_df = pd.DataFrame([
        {"Model": m, "MAE": metrics["results"][m]["test_mae"], "RMSE": metrics["results"][m]["test_rmse"]}
        for m in model_names
    ])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.barplot(data=comp_df, x="Model", y="MAE", hue="Model", legend=False, palette="Blues_d", ax=axes[0])
    axes[0].set_title("Test MAE Comparison (Lower is Better)")
    axes[0].tick_params(axis="x", rotation=15)
    sns.barplot(data=comp_df, x="Model", y="RMSE", hue="Model", legend=False, palette="Oranges_d", ax=axes[1])
    axes[1].set_title("Test RMSE Comparison (Lower is Better)")
    axes[1].tick_params(axis="x", rotation=15)
    plt.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "eval_error_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Actual vs Predicted for Best Model
    best_model = metrics["best_model"]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(sample["actual"], sample[best_model], alpha=0.25, s=12, color="#1f77b4")
    max_val = max(sample["actual"].max(), sample[best_model].max())
    ax.plot([0, max_val], [0, max_val], "r--", linewidth=1.2, label="Ideal (Actual = Predicted)")
    ax.set_title(f"Actual vs. Predicted Weekly Sales ({best_model})")
    ax.set_xlabel("Actual Weekly Sales")
    ax.set_ylabel("Predicted Weekly Sales")
    ax.legend()
    plt.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "eval_actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # 3. Residual Distribution
    residuals = sample["actual"] - sample[best_model]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.hist(residuals.clip(-50, 50), bins=50, color="#2ca02c", edgecolor="white")
    ax.axvline(0, color="red", linestyle="--", linewidth=1)
    ax.set_title(f"Residual Distribution ({best_model}, Clipped to [-50, 50])")
    ax.set_xlabel("Residual (Actual - Predicted)")
    ax.set_ylabel("Frequency")
    plt.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "eval_residuals.png", dpi=150)
    plt.close(fig)

    # 4. Feature Importance for Tree-Based Models
    for m_name, fname in [("Random Forest", "random_forest.pkl"), ("Gradient Boosting", "gradient_boosting.pkl")]:
        pipe = joblib.load(MODELS_DIR / fname)
        importances = pipe.named_steps["model"].feature_importances_
        fi_df = pd.DataFrame({"Feature": FEATURE_COLUMNS, "Importance": importances}).sort_values(
            "Importance", ascending=False
        )
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.barplot(data=fi_df, x="Importance", y="Feature", hue="Feature", legend=False, palette="viridis", ax=ax)
        ax.set_title(f"Feature Importance ({m_name})")
        plt.tight_layout()
        slug = m_name.lower().replace(" ", "_")
        fig.savefig(ARTIFACTS_DIR / f"eval_feature_importance_{slug}.png", dpi=150)
        plt.close(fig)

    print("Evaluation plots saved to artifacts/.")


if __name__ == "__main__":
    generate_evaluation_plots()
