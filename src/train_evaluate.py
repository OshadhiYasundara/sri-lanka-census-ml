import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pickle
import json
from pathlib import Path

from sklearn.model_selection import train_test_split, RandomizedSearchCV, KFold
from sklearn.metrics import mean_absolute_error, r2_score, mean_absolute_percentage_error
from sklearn.metrics import root_mean_squared_error
from sklearn.inspection import PartialDependenceDisplay
from xgboost import XGBRegressor

CLEAN_PATH  = Path("data/census_clean.csv")
MODEL_DIR   = Path("models")
FIGURES_DIR = Path("reports/figures")
MODEL_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

FEATURE_COLS = [
    "sex_ratio", "pct_youth", "pct_working", "log_population",
    "province_code", "district_code", "ds_code",
]
TARGET = "elderly_dependency_ratio"


def load_data():
    df = pd.read_csv(CLEAN_PATH)
    df = df.dropna(subset=FEATURE_COLS + [TARGET])
    return df[FEATURE_COLS], df[TARGET], df


def split_data(X, y):
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.1765, random_state=42)
    print(f"Train: {len(X_train)}  |  Val: {len(X_val)}  |  Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def tune_xgboost(X_train, y_train):
    param_dist = {
        "n_estimators":     [200, 400, 600, 800],
        "max_depth":        [3, 4, 5, 6, 7],
        "learning_rate":    [0.01, 0.05, 0.1, 0.2],
        "subsample":        [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 1.0],
        "reg_alpha":        [0, 0.1, 0.5, 1.0],
        "reg_lambda":       [1, 2, 5],
        "min_child_weight": [1, 3, 5],
    }
    model = XGBRegressor(objective="reg:squarederror", random_state=42,
                         tree_method="hist", n_jobs=-1)
    search = RandomizedSearchCV(
        model, param_distributions=param_dist, n_iter=40,
        scoring="neg_root_mean_squared_error",
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        random_state=42, n_jobs=-1, verbose=1,
    )
    search.fit(X_train, y_train)
    print(f"\nBest params: {search.best_params_}")
    return search.best_estimator_, search.best_params_


def evaluate(model, X, y, split_name="Test"):
    preds = model.predict(X)
    metrics = {
        "RMSE": root_mean_squared_error(y, preds),
        "MAE":  mean_absolute_error(y, preds),
        "R2":   r2_score(y, preds),
        "MAPE": mean_absolute_percentage_error(y, preds) * 100,
    }
    print(f"\n── {split_name} Metrics ──")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    return metrics, preds


def plot_predictions(y_true, y_pred):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].scatter(y_true, y_pred, alpha=0.3, s=10, color="#2196F3")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--", lw=1.5, label="Perfect fit")
    axes[0].set_xlabel("Actual EDR"); axes[0].set_ylabel("Predicted EDR")
    axes[0].set_title("Test Set: Actual vs Predicted"); axes[0].legend()
    residuals = y_true - y_pred
    axes[1].hist(residuals, bins=60, color="#4CAF50", edgecolor="white", alpha=0.8)
    axes[1].axvline(0, color="red", lw=1.5, linestyle="--")
    axes[1].set_xlabel("Residual (Actual − Predicted)"); axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "predictions_test.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[plot] Saved predictions_test.png")


def plot_feature_importance(model):
    fi = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    fi.plot(kind="barh", color="#FF7043", ax=ax)
    ax.set_title("XGBoost Feature Importance (gain)", fontsize=13)
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[plot] Saved feature_importance.png")


def plot_pdp(model, X_train):
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    PartialDependenceDisplay.from_estimator(
        model, X_train, features=list(range(4)),
        feature_names=FEATURE_COLS, ax=ax
    )
    plt.suptitle("Partial Dependence Plots", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "partial_dependence.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[plot] Saved partial_dependence.png")


def main():
    print("=" * 60)
    print("  XGBoost — Elderly Dependency Ratio Prediction")
    print("  Sri Lanka 2024 Census | GN Division Level")
    print("=" * 60)

    X, y, df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    print("\n[Step 1] Hyperparameter tuning …")
    best_model, best_params = tune_xgboost(X_train, y_train)

    print("\n[Step 2] Evaluating …")
    val_metrics,  val_preds  = evaluate(best_model, X_val,   y_val,   "Validation")
    test_metrics, test_preds = evaluate(best_model, X_test,  y_test,  "Test")
    train_metrics, _         = evaluate(best_model, X_train, y_train, "Train")

    print("\n[Step 3] Prediction plots …")
    plot_predictions(y_test, test_preds)

    print("\n[Step 4] Feature importance …")
    plot_feature_importance(best_model)

    print("\n[Step 5] Partial Dependence Plots …")
    plot_pdp(best_model, X_train)

    print("\n[Step 6] Saving model …")
    with open(MODEL_DIR / "xgb_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open(MODEL_DIR / "feature_cols.json", "w") as f:
        json.dump(FEATURE_COLS, f)

    metrics_all = {
        "train": {k: round(float(v), 4) for k, v in train_metrics.items()},
        "val":   {k: round(float(v), 4) for k, v in val_metrics.items()},
        "test":  {k: round(float(v), 4) for k, v in test_metrics.items()},
        "best_params": best_params,
    }
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics_all, f, indent=2)

    print("\n✅ Training complete! Now run: python src/explain.py")
    print(json.dumps(metrics_all, indent=2))


if __name__ == "__main__":
    main()
