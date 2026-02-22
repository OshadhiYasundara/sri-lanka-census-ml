import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import pickle
import json
from pathlib import Path

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sri Lanka Census ML | Elderly Dependency Predictor",
    page_icon="🇱🇰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load artefacts ────────────────────────────────────────────────────────────
MODEL_DIR   = Path(__file__).parent.parent / "models"
FIGURES_DIR = Path(__file__).parent.parent / "reports" / "figures"
DATA_PATH   = Path(__file__).parent.parent / "data" / "census_clean.csv"

@st.cache_resource
def load_model():
    with open(MODEL_DIR / "xgb_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(MODEL_DIR / "explainer.pkl", "rb") as f:
        raw = pickle.load(f)
    # explain.py saves as dict {"explainer": ..., "api_type": ...} — unwrap it
    if isinstance(raw, dict):
        explainer = raw["explainer"]
        api_type  = raw.get("api_type", "tree")
    else:
        explainer = raw
        api_type  = "tree"
    with open(MODEL_DIR / "feature_cols.json") as f:
        feature_cols = json.load(f)
    with open(MODEL_DIR / "metrics.json") as f:
        metrics = json.load(f)
    return model, explainer, api_type, feature_cols, metrics

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

def get_shap_values(explainer, api_type, X_arr):
    """Call SHAP correctly depending on which API was used in explain.py."""
    if api_type == "modern":
        return explainer(X_arr).values
    else:
        sv = explainer.shap_values(X_arr)
        return sv[0] if isinstance(sv, list) else sv


model, explainer, api_type, FEATURE_COLS, metrics = load_model()
df = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/1/11/Flag_of_Sri_Lanka.svg", width=120)
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🏠 Overview", "📊 EDA", "🤖 Model Performance", "🔍 XAI / Explainability", "🎯 Predict"]
)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Overview
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.title("🇱🇰 Sri Lanka Census 2024 — ML Model")
    st.subheader("Predicting Elderly Dependency Ratio at GN Division Level")

    st.markdown("""
    ### 📌 Problem Statement
    As Sri Lanka faces a **rapidly ageing population**, policy makers need to identify
    which Grama Niladhari (GN) Divisions face the highest elderly dependency burden —
    the ratio of elderly citizens (60+) relative to the working-age population (15–59).

    This tool uses an **XGBoost Regressor** trained on the **2024 Sri Lanka Census of
    Population and Housing** (provisional data at GN Division level) to:
    - **Predict** the Elderly Dependency Ratio for any GN division profile
    - **Explain** which demographic factors drive the prediction (SHAP, PDP)
    - **Inform** targeted social welfare, pension planning, and healthcare allocation

    ### 📐 Target Variable
    > **Elderly Dependency Ratio (EDR)** = (Pop 60+) / (Pop 15–59) × 100

    An EDR of 20 means there are 20 elderly citizens for every 100 working-age citizens.

    ### 🧠 Algorithm: XGBoost (eXtreme Gradient Boosting)
    XGBoost is an ensemble of decision trees built sequentially — each tree corrects
    the errors of the previous one (gradient boosting). Unlike standard decision trees
    or linear regression, it handles non-linear feature interactions and is robust to
    outliers, making it ideal for the skewed distribution seen in census data.
    """)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total GN Divisions", f"{len(df):,}")
    col2.metric("Avg EDR", f"{df['elderly_dependency_ratio'].mean():.1f}")
    col3.metric("Max EDR", f"{df['elderly_dependency_ratio'].max():.1f}")
    col4.metric("Min EDR", f"{df['elderly_dependency_ratio'].min():.1f}")

    st.info("👈 Use the sidebar to navigate between sections.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")

    tab1, tab2, tab3 = st.tabs(["Distribution", "By Province", "Correlations"])

    with tab1:
        st.subheader("Target Distribution — Elderly Dependency Ratio")
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        axes[0].hist(df["elderly_dependency_ratio"], bins=80, color="#2196F3",
                     edgecolor="white", alpha=0.85)
        axes[0].set_xlabel("Elderly Dependency Ratio", fontsize=11)
        axes[0].set_ylabel("# GN Divisions", fontsize=11)
        axes[0].set_title("Distribution of EDR", fontsize=12)
        axes[0].axvline(df["elderly_dependency_ratio"].mean(), color="red",
                        linestyle="--", label=f"Mean = {df['elderly_dependency_ratio'].mean():.1f}")
        axes[0].legend()

        axes[1].boxplot(df["elderly_dependency_ratio"], vert=False, patch_artist=True,
                        boxprops=dict(facecolor="#90CAF9"))
        axes[1].set_xlabel("Elderly Dependency Ratio", fontsize=11)
        axes[1].set_title("Box Plot", fontsize=12)
        plt.tight_layout()
        st.pyplot(fig)

        st.dataframe(df["elderly_dependency_ratio"].describe().rename("EDR").round(2))

    with tab2:
        st.subheader("EDR by Province")
        prov_stats = df.groupby("Province_Name")["elderly_dependency_ratio"].agg(
            ["mean", "median", "std", "count"]
        ).sort_values("mean", ascending=False).round(2)
        prov_stats.columns = ["Mean EDR", "Median EDR", "Std Dev", "GN Count"]

        fig, ax = plt.subplots(figsize=(12, 5))
        prov_stats["Mean EDR"].plot(kind="bar", ax=ax, color="#FF7043", edgecolor="white")
        ax.set_title("Mean Elderly Dependency Ratio by Province", fontsize=13)
        ax.set_ylabel("Mean EDR")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
        plt.tight_layout()
        st.pyplot(fig)
        st.dataframe(prov_stats)

    with tab3:
        st.subheader("Feature Correlations with EDR")
        num_cols = ["sex_ratio", "pct_youth", "pct_working", "log_population",
                    "elderly_dependency_ratio"]
        corr = df[num_cols].corr()

        fig, ax = plt.subplots(figsize=(8, 6))
        import matplotlib.colors as mcolors
        cax = ax.matshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        fig.colorbar(cax)
        ax.set_xticks(range(len(num_cols)))
        ax.set_yticks(range(len(num_cols)))
        ax.set_xticklabels(num_cols, rotation=45, ha="left", fontsize=9)
        ax.set_yticklabels(num_cols, fontsize=9)
        for i in range(len(num_cols)):
            for j in range(len(num_cols)):
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                        fontsize=8, color="black")
        plt.tight_layout()
        st.pyplot(fig)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Model Performance
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    st.title("🤖 Model Training & Evaluation")

    st.subheader("Algorithm: XGBoost Regressor")
    st.markdown("""
    **Why XGBoost?**
    - Not covered in standard ML lectures (which typically cover Decision Trees, kNN, Logistic Regression, SVM)
    - Handles non-linear interactions between demographic features naturally
    - Built-in regularisation (L1/L2) reduces overfitting on skewed census distributions
    - Native SHAP support provides theoretically grounded explainability
    - State-of-the-art performance on tabular data (winner of many Kaggle competitions)
    """)

    st.subheader("Performance Metrics")
    col1, col2, col3 = st.columns(3)
    for col, split in zip([col1, col2, col3], ["train", "val", "test"]):
        m = metrics[split]
        col.markdown(f"**{split.capitalize()} Set**")
        col.metric("R²",   f"{m['R2']:.4f}")
        col.metric("RMSE", f"{m['RMSE']:.4f}")
        col.metric("MAE",  f"{m['MAE']:.4f}")
        col.metric("MAPE", f"{m['MAPE']:.2f}%")

    st.subheader("Best Hyperparameters")
    st.json(metrics.get("best_params", {}))

    st.subheader("Actual vs Predicted (Test Set)")
    if (FIGURES_DIR / "predictions_test.png").exists():
        st.image(str(FIGURES_DIR / "predictions_test.png"))

    st.subheader("Feature Importance (XGBoost gain)")
    if (FIGURES_DIR / "feature_importance.png").exists():
        st.image(str(FIGURES_DIR / "feature_importance.png"))

    st.subheader("Partial Dependence Plots")
    if (FIGURES_DIR / "partial_dependence.png").exists():
        st.image(str(FIGURES_DIR / "partial_dependence.png"))

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — XAI / Explainability
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 XAI / Explainability":
    st.title("🔍 Explainability — SHAP Analysis")

    st.markdown("""
    **SHAP (SHapley Additive exPlanations)** uses game theory to assign each feature
    a fair contribution score for every individual prediction.
    - A **positive SHAP value** means the feature pushed the prediction *higher* (more elderly dependents)
    - A **negative SHAP value** means it pushed the prediction *lower*
    """)

    st.subheader("Global Feature Importance (Mean |SHAP|)")
    if (FIGURES_DIR / "shap_bar.png").exists():
        st.image(str(FIGURES_DIR / "shap_bar.png"))

    st.subheader("SHAP Beeswarm Plot (all test samples)")
    if (FIGURES_DIR / "shap_beeswarm.png").exists():
        st.image(str(FIGURES_DIR / "shap_beeswarm.png"))
    st.caption("Each dot is one GN Division. Colour = feature value (red=high, blue=low).")

    st.subheader("Dependence Plot — Top Feature")
    if (FIGURES_DIR / "shap_dependence_top.png").exists():
        st.image(str(FIGURES_DIR / "shap_dependence_top.png"))
    st.caption("Shows how the top feature's value changes SHAP impact, coloured by an interacting feature.")

    st.subheader("Local Explanation — Waterfall Chart")
    st.markdown("Pick a GN Division from your dataset to see a per-instance SHAP breakdown.")
    sample_idx = st.slider("Sample index", 0, len(df) - 1, 0)
    row = df[FEATURE_COLS].iloc[[sample_idx]]
    sv  = get_shap_values(explainer, api_type, row.values)[0]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#EF5350" if v > 0 else "#42A5F5" for v in sv]
    ax.barh(FEATURE_COLS, sv, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(
        f"Local SHAP — {df['GN_Division_Name'].iloc[sample_idx]} "
        f"(Prediction: {model.predict(row)[0]:.2f})",
        fontsize=12
    )
    ax.set_xlabel("SHAP value (impact on prediction)")
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("**Domain Interpretation:**")
    st.info(
        "- `pct_youth` (% aged 0-14) strongly *lowers* EDR — more young people = relatively fewer elderly.\n"
        "- `pct_working` (% aged 15-59) similarly reduces EDR as denominator grows.\n"
        "- `province_code` captures structural regional differences (rural North/Central vs urban Western).\n"
        "- `sex_ratio` shows that male-skewed areas tend to have slightly lower EDR, consistent with male-biased labour migration in Sri Lanka.\n"
        "- These patterns align with established demographic transition theory and Sri Lanka's known ageing patterns."
    )

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Predict
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Predict":
    st.title("🎯 Make a Prediction")
    st.markdown("""
    Enter the demographic profile of a GN Division to predict its
    **Elderly Dependency Ratio** and see an instant explanation.
    """)

    col1, col2 = st.columns(2)
    with col1:
        total_pop   = st.number_input("Total Population", min_value=100, max_value=100000, value=5000, step=100)
        male_pop    = st.number_input("Male Population", min_value=50, max_value=50000, value=2500, step=50)
        female_pop  = total_pop - male_pop

        age_0_14    = st.number_input("Population aged 0–14", min_value=0, max_value=50000, value=1000, step=50)
        age_15_59   = st.number_input("Population aged 15–59", min_value=0, max_value=70000, value=3200, step=50)
        age_60_64   = st.number_input("Population aged 60–64", min_value=0, max_value=10000, value=400, step=10)
        age_65plus  = st.number_input("Population aged 65+", min_value=0, max_value=10000, value=400, step=10)

    with col2:
        province    = st.selectbox("Province", sorted(df["Province_Name"].unique()))
        prov_code   = int(df[df["Province_Name"] == province]["province_code"].mode()[0])

        district    = st.selectbox("District", sorted(df[df["Province_Name"] == province]["District_Name"].unique()))
        dist_code   = int(df[df["District_Name"] == district]["district_code"].mode()[0])
        ds_code_val = int(df[df["District_Name"] == district]["ds_code"].mode()[0])

    if st.button("🔮 Predict Elderly Dependency Ratio", type="primary"):
        # Build feature vector
        sex_ratio   = (male_pop / max(female_pop, 1)) * 100
        pct_youth   = age_0_14 / max(total_pop, 1)
        pct_working = age_15_59 / max(total_pop, 1)
        log_pop     = np.log1p(total_pop)

        X_input = pd.DataFrame([[
            sex_ratio, pct_youth, pct_working, log_pop,
            prov_code, dist_code, ds_code_val
        ]], columns=FEATURE_COLS)

        pred   = model.predict(X_input)[0]
        actual_edr = (age_60_64 + age_65plus) / max(age_15_59, 1) * 100

        st.markdown("---")
        res1, res2 = st.columns(2)
        res1.metric("🔮 Predicted EDR", f"{pred:.2f}")
        res2.metric("📐 Calculated EDR (from inputs)", f"{actual_edr:.2f}")

        if pred < 15:
            st.success("✅ Low elderly dependency — relatively young population.")
        elif pred < 30:
            st.warning("⚠️ Moderate elderly dependency — ageing pressure building.")
        else:
            st.error("🔴 High elderly dependency — significant social welfare & healthcare needs.")

        # SHAP waterfall
        sv = get_shap_values(explainer, api_type, X_input.values)[0]
        fig, ax = plt.subplots(figsize=(10, 4))
        colors = ["#EF5350" if v > 0 else "#42A5F5" for v in sv]
        bars = ax.barh(FEATURE_COLS, sv, color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"SHAP Explanation for this prediction (EDR = {pred:.2f})", fontsize=12)
        ax.set_xlabel("SHAP value")
        for bar, val in zip(bars, sv):
            ax.text(val + (0.1 if val >= 0 else -0.1), bar.get_y() + bar.get_height() / 2,
                    f"{val:+.3f}", va="center", ha="left" if val >= 0 else "right", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)

        st.caption(
            "Red bars = factors increasing EDR (more elderly dependence). "
            "Blue bars = factors decreasing EDR."
        )

# ── Footer ────────────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Dataset:** Sri Lanka Census 2024 (Provisional)\n\n"
    "**Algorithm:** XGBoost Regressor\n\n"
    "**Explainability:** SHAP + PDP\n\n"
)
