from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "2017_2018"
OUT_DIR = PROJECT_ROOT / "data" / "processed"
OUT_FILE = OUT_DIR / "nhanes_2017_2018_analytic.csv"

FILES = [
    "DEMO_J",
    "BMX_J",
    "BPX_J",
    "BPQ_J",
    "DIQ_J",
    "MCQ_J",
    "KIQ_U_J",
    "HSQ_J",
    "SMQ_J",
    "PAQ_J",
    "ALQ_J",
    "DBQ_J",
    "GHB_J",
    "BIOPRO_J",
    "ALB_CR_J",
]


def read_xpt(file_stem: str) -> pd.DataFrame:
    path = RAW_DIR / f"{file_stem}.XPT"
    if not path.exists():
        raise FileNotFoundError(f"Missing raw NHANES file: {path}")
    return pd.read_sas(path, format="xport", encoding="utf-8")


def valid_yes(series: pd.Series) -> pd.Series:
    return series.eq(1)


def valid_no(series: pd.Series) -> pd.Series:
    return series.eq(2)


def yes_no_flag(series: pd.Series) -> pd.Series:
    flag = pd.Series(pd.NA, index=series.index, dtype="boolean")
    flag[valid_yes(series)] = True
    flag[valid_no(series)] = False
    return flag


def map_codes(
    series: pd.Series, mapping: dict, missing_codes: tuple[int, ...] = (7, 9, 77, 99, 777, 999)
) -> pd.Series:
    clean = series.where(~series.isin(missing_codes))
    return clean.map(mapping)


def mean_available(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    return df[columns].replace(0, np.nan).mean(axis=1, skipna=True)


def ckd_epi_2021_creatinine(
    serum_creatinine: pd.Series, age: pd.Series, sex_code: pd.Series
) -> pd.Series:
    scr = serum_creatinine.astype(float)
    female = sex_code.eq(2)
    kappa = np.where(female, 0.7, 0.9)
    alpha = np.where(female, -0.241, -0.302)

    ratio = scr / kappa
    egfr = (
        142
        * np.minimum(ratio, 1) ** alpha
        * np.maximum(ratio, 1) ** -1.200
        * 0.9938 ** age.astype(float)
        * np.where(female, 1.012, 1.0)
    )
    return pd.Series(egfr, index=serum_creatinine.index)


def any_true_nullable(flags: list[pd.Series]) -> pd.Series:
    frame = pd.concat(flags, axis=1)
    result = pd.Series(pd.NA, index=frame.index, dtype="boolean")
    has_true = frame.eq(True).any(axis=1)
    has_observed = frame.notna().any(axis=1)
    result[has_true] = True
    result[has_observed & ~has_true] = False
    return result


def build_dataset() -> pd.DataFrame:
    data = read_xpt("DEMO_J")
    for file_stem in FILES[1:]:
        data = data.merge(read_xpt(file_stem), on="SEQN", how="left")

    adults = data.loc[data["RIDAGEYR"].ge(20)].copy()

    adults["age"] = adults["RIDAGEYR"]
    adults["sex"] = map_codes(adults["RIAGENDR"], {1: "Male", 2: "Female"})
    adults["race_ethnicity"] = map_codes(
        adults["RIDRETH3"],
        {
            1: "Mexican American",
            2: "Other Hispanic",
            3: "Non-Hispanic White",
            4: "Non-Hispanic Black",
            6: "Non-Hispanic Asian",
            7: "Other/multiracial",
        },
        missing_codes=(77, 99, 777, 999),
    )
    adults["education"] = map_codes(
        adults["DMDEDUC2"],
        {
            1: "Less than 9th grade",
            2: "9th-11th grade",
            3: "High school/GED",
            4: "Some college/AA",
            5: "College graduate or above",
        },
    )
    adults["family_poverty_income_ratio"] = adults["INDFMPIR"]
    adults["bmi"] = adults["BMXBMI"]
    adults["self_rated_health"] = map_codes(
        adults["HSD010"],
        {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"},
    )
    adults["diet_quality"] = map_codes(
        adults["DBQ700"],
        {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"},
    )

    smoked_100 = adults["SMQ020"].eq(1)
    current_smoke = adults["SMQ040"].isin([1, 2])
    former_smoke = adults["SMQ040"].eq(3)
    adults["smoking_status"] = pd.Series(np.nan, index=adults.index, dtype="object")
    adults.loc[smoked_100 & current_smoke, "smoking_status"] = "Current smoker"
    adults.loc[smoked_100 & former_smoke, "smoking_status"] = "Former smoker"
    adults.loc[adults["SMQ020"].eq(2), "smoking_status"] = "Never smoker"

    activity_columns = ["PAQ605", "PAQ620", "PAQ650", "PAQ665"]
    activity_frame = adults[activity_columns].where(~adults[activity_columns].isin([7, 9]))
    adults["any_moderate_vigorous_activity"] = activity_frame.eq(1).any(axis=1).astype(
        "boolean"
    )
    adults.loc[activity_frame.isna().all(axis=1), "any_moderate_vigorous_activity"] = pd.NA

    adults["alcohol_ever"] = map_codes(adults["ALQ111"], {1: "Yes", 2: "No"})

    systolic_cols = ["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"]
    diastolic_cols = ["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"]
    adults["mean_systolic_bp"] = mean_available(adults, systolic_cols)
    adults["mean_diastolic_bp"] = mean_available(adults, diastolic_cols)

    diagnosed_diabetes = yes_no_flag(adults["DIQ010"])
    measured_diabetes = adults["LBXGH"].ge(6.5)
    adults["diabetes"] = any_true_nullable([diagnosed_diabetes, measured_diabetes])

    measured_hypertension = adults["mean_systolic_bp"].ge(130) | adults[
        "mean_diastolic_bp"
    ].ge(80)
    medication_hypertension = yes_no_flag(adults["BPQ040A"])
    told_hypertension = yes_no_flag(adults["BPQ020"])
    adults["hypertension"] = any_true_nullable(
        [measured_hypertension.astype("boolean"), medication_hypertension, told_hypertension]
    )

    cvd_cols = ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]
    adults["cardiovascular_disease_or_stroke"] = any_true_nullable(
        [yes_no_flag(adults[col]) for col in cvd_cols]
    )

    adults["egfr_ckd_epi_2021"] = ckd_epi_2021_creatinine(
        adults["LBXSCR"], adults["RIDAGEYR"], adults["RIAGENDR"]
    )
    measured_ckd = adults["egfr_ckd_epi_2021"].lt(60) | adults["URDACT"].ge(30)
    told_kidney = yes_no_flag(adults["KIQ022"])
    adults["chronic_kidney_disease"] = any_true_nullable(
        [measured_ckd.astype("boolean"), told_kidney]
    )

    outcome_components = [
        adults["diabetes"],
        adults["hypertension"],
        adults["cardiovascular_disease_or_stroke"],
        adults["chronic_kidney_disease"],
    ]
    adults["elevated_chronic_risk"] = any_true_nullable(outcome_components)
    adults["chronic_condition_count"] = pd.concat(outcome_components, axis=1).sum(axis=1)

    keep_cols = [
        "SEQN",
        "WTINT2YR",
        "WTMEC2YR",
        "SDMVPSU",
        "SDMVSTRA",
        "age",
        "sex",
        "race_ethnicity",
        "education",
        "family_poverty_income_ratio",
        "bmi",
        "self_rated_health",
        "diet_quality",
        "smoking_status",
        "any_moderate_vigorous_activity",
        "alcohol_ever",
        "mean_systolic_bp",
        "mean_diastolic_bp",
        "LBXGH",
        "LBXSCR",
        "URDACT",
        "egfr_ckd_epi_2021",
        "diabetes",
        "hypertension",
        "cardiovascular_disease_or_stroke",
        "chronic_kidney_disease",
        "chronic_condition_count",
        "elevated_chronic_risk",
    ]
    analytic = adults[keep_cols].copy()
    analytic = analytic.dropna(subset=["elevated_chronic_risk"])

    for col in [
        "diabetes",
        "hypertension",
        "cardiovascular_disease_or_stroke",
        "chronic_kidney_disease",
    ]:
        analytic[col] = analytic[col].astype("Int64")
    analytic["elevated_chronic_risk"] = analytic["elevated_chronic_risk"].astype(int)

    return analytic


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    analytic = build_dataset()
    analytic.to_csv(OUT_FILE, index=False)

    print(f"Wrote {OUT_FILE}")
    print(f"Rows: {analytic.shape[0]:,}")
    print(f"Columns: {analytic.shape[1]:,}")
    print("Outcome prevalence:")
    print(analytic["elevated_chronic_risk"].value_counts(dropna=False).sort_index())
    print("\nMissingness in model predictor candidates:")
    predictors = [
        "age",
        "sex",
        "race_ethnicity",
        "education",
        "family_poverty_income_ratio",
        "bmi",
        "self_rated_health",
        "diet_quality",
        "smoking_status",
        "any_moderate_vigorous_activity",
        "alcohol_ever",
    ]
    print(analytic[predictors].isna().sum().sort_values(ascending=False))


if __name__ == "__main__":
    main()
