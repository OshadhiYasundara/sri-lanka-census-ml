# 🇱🇰 Sri Lanka Census 2024 — Elderly Dependency Ratio Predictor

> Predicting the Elderly Dependency Ratio at Grama Niladhari Division level
> using XGBoost with full SHAP explainability and a Streamlit frontend.

---

## 🚀 Setup Instructions

### Step 1 — Python Environment

```bash
# Create a virtual environment (recommended)
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate
```

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Add Your Data

Place your census CSV file in the `data/` folder and rename it:
```
data/census_gn.csv
```
Make sure it has these columns:
`Province_Code, Province_Name, District_Code, District_Name, DS_Division_Code,
DS_Division_Name, GN_Division_Code, GN_Division_Name, GN_Division_Number,
Sex_Total, Male, Female, Age_Total, Age_0_14, Age_15_59, Age_60_64, Age_65_Above`

### Step 4 — Preprocess

```bash
python src/preprocess.py
```

This generates `data/census_clean.csv`.

### Step 5 — Train the Model

```bash
python src/train_evaluate.py
```

This will:
- Run RandomizedSearchCV hyperparameter tuning (≈3-5 min)
- Evaluate on train/val/test splits
- Generate all SHAP and PDP plots in `reports/figures/`
- Save model artefacts to `models/`

### Step 6 — Launch the Streamlit App

```bash
streamlit run app/streamlit_app.py
```

Open your browser at: **http://localhost:8501**

---

## 🧠 Algorithm: XGBoost

XGBoost (eXtreme Gradient Boosting) builds an ensemble of decision trees
sequentially. Each new tree corrects the residual errors of all previous trees
using gradient descent in function space. Key advantages:

- Handles non-linear feature interactions
- Built-in L1/L2 regularization prevents overfitting
- Native SHAP support for theoretically grounded explanations
- Robust to outliers (common in census data)
- Not covered in standard ML syllabi (goes beyond Decision Trees, kNN, etc.)

---

## 🎯 Problem & Target Variable

**Elderly Dependency Ratio (EDR)** = (Population 60+) / (Population 15–59) × 100

A high EDR indicates that a GN Division has a higher proportion of elderly
citizens relative to its working-age population — signaling increased demand for
pensions, healthcare, and social services.

**Why this matters:** Sri Lanka's overall elderly population is growing rapidly.
Identifying high-EDR GN divisions enables targeted resource allocation by the
Department of Social Services and Ministry of Health.

---

## 📊 Features Used

| Feature | Description |
|---|---|
| `sex_ratio` | Males per 100 females |
| `pct_youth` | Share of population aged 0–14 |
| `pct_working` | Share of population aged 15–59 |
| `log_population` | Log-transformed total population |
| `province_code` | Province (1–9) |
| `district_code` | District code |
| `ds_code` | Divisional Secretariat code |

---

## 📈 Explainability Methods

1. **SHAP (SHapley Additive exPlanations)** — global + local feature attribution
2. **SHAP Beeswarm** — distributional view across all samples
3. **SHAP Dependence Plot** — feature interaction visualization
4. **XGBoost Feature Importance (gain)** — tree-based importance
5. **Partial Dependence Plots (PDP)** — marginal effect of each feature

---
