import pandas as pd
import numpy as np
from pathlib import Path

RAW_PATH   = Path("data/census_gn.csv")
CLEAN_PATH = Path("data/census_clean.csv")


def load_and_engineer(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)

    # 1. Rename for convenience 
    df.columns = df.columns.str.strip()

    # 2. Force numeric columns (some may be read as strings) ───
    numeric_cols = [
        "Sex_Total", "Male", "Female", "Age_Total",
        "Age_0_14", "Age_15_59", "Age_60_64", "Age_65_Above",
        "Province_Code", "District_Code", "DS_Division_Code"
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3. Drop rows with missing population totals
    df = df.dropna(subset=["Sex_Total", "Age_Total"])
    df = df[df["Sex_Total"] > 0].copy()

    # 3. Derived demographic features 
    # Sex ratio (males per 100 females)
    df["sex_ratio"] = (df["Male"] / df["Female"].replace(0, np.nan)) * 100

    # Age group shares
    df["pct_youth"]   = df["Age_0_14"]    / df["Age_Total"]   # 0-14
    df["pct_working"] = df["Age_15_59"]   / df["Age_Total"]   # 15-59
    df["pct_old"]     = (df["Age_60_64"] + df["Age_65_Above"]) / df["Age_Total"]  # 60+

    # 4. TARGET variable 
    # Elderly Dependency Ratio = elderly / working-age  (per 100)
    # Higher → more pressure on working-age population to support elderly
    elderly    = df["Age_60_64"] + df["Age_65_Above"]
    working    = df["Age_15_59"].replace(0, np.nan)
    df["elderly_dependency_ratio"] = (elderly / working) * 100

    # 5. Population size features 
    df["log_population"] = np.log1p(df["Sex_Total"])

    # 6. Province-level label encoding 
    df["province_code"] = df["Province_Code"].astype(int)
    df["district_code"] = df["District_Code"].astype(int)
    df["ds_code"]       = df["DS_Division_Code"].astype(int)

    # 7. Drop rows where target is NaN / inf
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["elderly_dependency_ratio"])

    # 8. Keep only useful columns 
    keep = [
        # identifiers (not used as features)
        "Province_Name", "District_Name", "DS_Division_Name", "GN_Division_Name",
        # engineered features
        "sex_ratio", "pct_youth", "pct_working",
        "log_population", "province_code", "district_code", "ds_code",
        "Age_0_14", "Age_15_59", "Age_60_64", "Age_65_Above",
        "Male", "Female", "Sex_Total",
        # target
        "elderly_dependency_ratio",
    ]
    df = df[keep].copy()

    print(f"[preprocess] Dataset shape: {df.shape}")
    print(f"[preprocess] Target stats:\n{df['elderly_dependency_ratio'].describe().round(2)}")
    return df


if __name__ == "__main__":
    df = load_and_engineer()
    df.to_csv(CLEAN_PATH, index=False)
    print(f"[preprocess] Saved → {CLEAN_PATH}")
