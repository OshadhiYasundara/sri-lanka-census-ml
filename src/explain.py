
import warnings
warnings.filterwarnings("ignore")
import subprocess
import sys
import os


print("🔄 Upgrading SHAP to latest version...")
subprocess.check_call([sys.executable, "-m", "pip", "install",
                       "--upgrade", "shap", "-q"])
print("✓ SHAP upgraded")


import json
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import shap
import xgboost as xgb
from xgboost import XGBRegressor

print(f"   shap version    : {shap.__version__}")
print(f"   xgboost version : {xgb.__version__}")

#Paths 
MODEL_DIR   = Path("models")
FIGURES_DIR = Path("reports/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
CLEAN_PATH  = Path("data/census_clean.csv")

FEATURE_COLS = [
    "sex_ratio", "pct_youth", "pct_working", "log_population",
    "province_code", "district_code", "ds_code",
]
TARGET = "elderly_dependency_ratio"


def load_artifacts():
    print("\n📦 Loading model and data...")
    with open(MODEL_DIR / "xgb_model.pkl", "rb") as f:
        model = pickle.load(f)
    df = pd.read_csv(CLEAN_PATH).dropna(subset=FEATURE_COLS + [TARGET])
    X  = df[FEATURE_COLS]
    y  = df[TARGET]
    print(f"✓ Loaded | {X.shape[0]} rows × {X.shape[1]} features")
    return model, X, y, df


def build_explainer(model, X):
    """
    Try multiple SHAP strategies in order until one works.
    Strategy 1: shap.Explainer (newest API - works with shap >= 0.41)
    Strategy 2: TreeExplainer with DMatrix (bypasses sklearn wrapper)
    Strategy 3: KernelExplainer (slowest but always works)
    """
    print("\n🔧 Building SHAP explainer...")
    X_arr = X.values

    # Strategy 1: Modern shap.Explainer 
    try:
        explainer = shap.Explainer(model.predict, X_arr[:100])
        _ = explainer(X_arr[:5])   # test it works
        print("✓ Using shap.Explainer (modern API)")
        return explainer, "modern"
    except Exception as e:
        print(f"   Strategy 1 failed: {e}")

    # Strategy 2: TreeExplainer via DMatrix
    try:
        booster   = model.get_booster()
        dmat      = xgb.DMatrix(X_arr, feature_names=FEATURE_COLS)
        explainer = shap.TreeExplainer(booster)
        _ = explainer.shap_values(X_arr[:5])  # test it works
        print("✓ Using TreeExplainer with booster")
        return explainer, "tree"
    except Exception as e:
        print(f"   Strategy 2 failed: {e}")

    # Strategy 3: KernelExplainer 
    print("   Using KernelExplainer (slower but guaranteed to work)...")
    background = shap.sample(X_arr, 100)
    explainer  = shap.KernelExplainer(model.predict, background)
    print("✓ Using KernelExplainer")
    return explainer, "kernel"


def compute_shap_values(explainer, X, api_type):
    """Compute SHAP values handling both old and new API."""
    print("\n🧮 Computing SHAP values (may take ~1 minute)...")
    X_arr = X.values

    if api_type == "modern":
        sv = explainer(X_arr).values
    else:
        sv = explainer.shap_values(X_arr)
        if isinstance(sv, list):
            sv = sv[0]  # regression returns single array

    print(f"✓ SHAP values computed — shape: {sv.shape}")
    return sv


def global_importance(shap_vals, feature_names):
    print("\n⭐ FEATURE IMPORTANCE (Mean |SHAP|)")
    print("-" * 55)
    imp = pd.DataFrame({
        "Feature": feature_names,
        "Impact":  np.abs(shap_vals).mean(axis=0)
    }).sort_values("Impact", ascending=False)

    max_i = imp["Impact"].max()
    for i, (_, row) in enumerate(imp.iterrows(), 1):
        bar = "█" * int(row["Impact"] / max_i * 28)
        print(f"  {i}. {row['Feature']:20s} {bar} {row['Impact']:.4f}")
    return imp


def save_plots(shap_vals, X, feature_names, explainer, api_type, y, df):
    X_arr = X.values

    # Beeswarm 
    try:
        fig, _ = plt.subplots(figsize=(10, 6))
        shap.summary_plot(shap_vals, X_arr, feature_names=feature_names,
                          show=False, plot_size=None)
        plt.title("SHAP Beeswarm — Elderly Dependency Ratio", fontsize=13)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("✓ Saved shap_beeswarm.png")
    except Exception as e:
        print(f"  beeswarm skipped: {e}")

    # Bar
    try:
        fig, _ = plt.subplots(figsize=(9, 5))
        shap.summary_plot(shap_vals, X_arr, feature_names=feature_names,
                          plot_type="bar", show=False, plot_size=None)
        plt.title("Mean |SHAP| — Global Feature Importance", fontsize=13)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "shap_bar.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("✓ Saved shap_bar.png")
    except Exception as e:
        print(f"  bar skipped: {e}")

    # Dependence 
    try:
        top_idx = int(np.abs(shap_vals).mean(axis=0).argmax())
        fig, ax = plt.subplots(figsize=(9, 5))
        shap.dependence_plot(top_idx, shap_vals, X_arr,
                             feature_names=feature_names, ax=ax, show=False)
        plt.title(f"SHAP Dependence — {feature_names[top_idx]}", fontsize=13)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "shap_dependence_top.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("✓ Saved shap_dependence_top.png")
    except Exception as e:
        print(f"  dependence skipped: {e}")

    # Local waterfall
    try:
        idx     = 0
        sv_row  = shap_vals[idx]
        gn      = df["GN_Division_Name"].iloc[idx] if "GN_Division_Name" in df.columns else "Sample 0"
        pred    = float(sv_row.sum() + explainer.expected_value)

        contrib = pd.DataFrame({
            "Feature": feature_names,
            "SHAP":    sv_row
        }).sort_values("SHAP")

        fig, ax = plt.subplots(figsize=(10, 5))
        colors  = ["#EF5350" if v > 0 else "#42A5F5" for v in contrib["SHAP"]]
        ax.barh(contrib["Feature"], contrib["SHAP"], color=colors)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"Local SHAP — {gn}  (Predicted EDR: {pred:.2f})", fontsize=12)
        ax.set_xlabel("SHAP value")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "shap_local_waterfall.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("✓ Saved shap_local_waterfall.png")
    except Exception as e:
        print(f"  waterfall skipped: {e}")


def main():
    print("=" * 60)
    print("  SHAP Explainability — Sri Lanka Census 2024")
    print("  Elderly Dependency Ratio | XGBoost")
    print("=" * 60)

    model, X, y, df = load_artifacts()
    explainer, api_type = build_explainer(model, X)
    shap_vals = compute_shap_values(explainer, X, api_type)

    global_importance(shap_vals, FEATURE_COLS)

    print("\n📈 Saving plots...")
    save_plots(shap_vals, X, FEATURE_COLS, explainer, api_type, y, df)

    # Save explainer for Streamlit
    with open(MODEL_DIR / "explainer.pkl", "wb") as f:
        pickle.dump({"explainer": explainer, "api_type": api_type}, f)
    print(f"✓ Explainer saved to models/explainer.pkl")

    print("\n" + "=" * 60)
    print("✅ EXPLAINABILITY COMPLETE")
    print("   All plots saved to reports/figures/")
    print("=" * 60)


if __name__ == "__main__":
    main()
