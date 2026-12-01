from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "nhanes_2017_2018_analytic.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLE_DIR = RESULTS_DIR / "tables"
FIGURE_DIR = RESULTS_DIR / "figures"
PREDICTION_FILE = RESULTS_DIR / "model_predictions_test.csv"

RANDOM_STATE = 2026
THRESHOLD = 0.50

NUMERIC_PREDICTORS = [
    "age",
    "family_poverty_income_ratio",
    "bmi",
]

CATEGORICAL_PREDICTORS = [
    "sex",
    "race_ethnicity",
    "education",
    "self_rated_health",
    "diet_quality",
    "smoking_status",
    "any_moderate_vigorous_activity",
    "alcohol_ever",
]

PREDICTORS = NUMERIC_PREDICTORS + CATEGORICAL_PREDICTORS
TARGET = "elevated_chronic_risk"


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return np.nan
    return numerator / denominator


def prepare_dataframe() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    df["age_group"] = pd.cut(
        df["age"],
        bins=[20, 40, 60, np.inf],
        labels=["20-39", "40-59", "60+"],
        right=False,
    )
    df["income_group"] = pd.cut(
        df["family_poverty_income_ratio"],
        bins=[-np.inf, 1.3, 3.0, np.inf],
        labels=["PIR <1.3", "PIR 1.3-2.99", "PIR >=3.0"],
        right=False,
    )
    return df


def format_mean_sd(series: pd.Series) -> str:
    clean = series.dropna()
    if clean.empty:
        return ""
    return f"{clean.mean():.2f} ({clean.std():.2f})"


def format_median_iqr(series: pd.Series) -> str:
    clean = series.dropna()
    if clean.empty:
        return ""
    q1, q3 = clean.quantile([0.25, 0.75])
    return f"{clean.median():.2f} [{q1:.2f}, {q3:.2f}]"


def format_n_percent(count: int, denominator: int) -> str:
    return f"{count:,} ({safe_divide(count, denominator) * 100:.1f}%)"


def make_table_one(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = {
        "Overall": df,
        "No elevated risk": df[df[TARGET] == 0],
        "Elevated risk": df[df[TARGET] == 1],
    }

    numeric_vars = ["age", "family_poverty_income_ratio", "bmi"]
    categorical_vars = [
        "sex",
        "race_ethnicity",
        "education",
        "self_rated_health",
        "diet_quality",
        "smoking_status",
        "any_moderate_vigorous_activity",
        "alcohol_ever",
        "age_group",
        "income_group",
    ]

    rows.append(
        {
            "variable": "N",
            "level_or_statistic": "Participants",
            **{name: f"{len(group):,}" for name, group in groups.items()},
        }
    )

    for var in numeric_vars:
        rows.append(
            {
                "variable": var,
                "level_or_statistic": "Mean (SD)",
                **{name: format_mean_sd(group[var]) for name, group in groups.items()},
            }
        )
        rows.append(
            {
                "variable": var,
                "level_or_statistic": "Median [IQR]",
                **{name: format_median_iqr(group[var]) for name, group in groups.items()},
            }
        )

    for var in categorical_vars:
        levels = (
            df[var]
            .astype("object")
            .where(df[var].notna(), "Missing")
            .value_counts(dropna=False)
            .index.tolist()
        )
        for level in levels:
            row = {"variable": var, "level_or_statistic": str(level)}
            for name, group in groups.items():
                values = group[var].astype("object").where(group[var].notna(), "Missing")
                count = int(values.eq(level).sum())
                row[name] = format_n_percent(count, len(group))
            rows.append(row)

    return pd.DataFrame(rows)


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_PREDICTORS),
            ("categorical", categorical_pipeline, CATEGORICAL_PREDICTORS),
        ]
    )


def make_models() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    LogisticRegression(max_iter=2000, solver="lbfgs", random_state=RANDOM_STATE),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=500,
                        min_samples_leaf=10,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def calculate_metrics(model_name: str, y_true: pd.Series, y_prob: np.ndarray) -> dict:
    y_pred = (y_prob >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "model": model_name,
        "threshold": THRESHOLD,
        "n": int(len(y_true)),
        "auc": roc_auc_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity": safe_divide(tp, tp + fn),
        "specificity": safe_divide(tn, tn + fp),
        "false_negative_rate": safe_divide(fn, fn + tp),
        "false_positive_rate": safe_divide(fp, fp + tn),
        "positive_predictive_value": safe_divide(tp, tp + fp),
        "negative_predictive_value": safe_divide(tn, tn + fn),
        "brier_score": brier_score_loss(y_true, y_prob),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def subgroup_false_negative_rates(predictions: pd.DataFrame) -> pd.DataFrame:
    subgroup_vars = ["sex", "age_group", "income_group", "education", "race_ethnicity"]
    rows = []
    for model_name in predictions["model"].unique():
        model_df = predictions[predictions["model"] == model_name]
        for subgroup in subgroup_vars:
            values = model_df[subgroup].astype("object").where(model_df[subgroup].notna(), "Missing")
            for level in values.unique():
                subset = model_df[values.eq(level)]
                positives = subset[subset[TARGET] == 1]
                fn = int(((positives["predicted_class"] == 0)).sum())
                tp = int(((positives["predicted_class"] == 1)).sum())
                rows.append(
                    {
                        "model": model_name,
                        "subgroup": subgroup,
                        "level": str(level),
                        "n": int(len(subset)),
                        "actual_positives": int(len(positives)),
                        "false_negatives": fn,
                        "true_positives": tp,
                        "false_negative_rate": safe_divide(fn, fn + tp),
                        "sensitivity": safe_divide(tp, fn + tp),
                        "observed_prevalence": subset[TARGET].mean(),
                        "mean_predicted_risk": subset["predicted_risk"].mean(),
                    }
                )
    return pd.DataFrame(rows)


def calibration_bins(
    frame: pd.DataFrame, model_name: str, subgroup: str = "overall", level: str = "overall"
) -> pd.DataFrame:
    work = frame.copy()
    if work["predicted_risk"].nunique() < 2:
        return pd.DataFrame()
    try:
        work["risk_bin"] = pd.qcut(
            work["predicted_risk"], q=10, duplicates="drop", labels=False
        )
    except ValueError:
        return pd.DataFrame()
    grouped = (
        work.groupby("risk_bin", observed=True)
        .agg(
            n=(TARGET, "size"),
            mean_predicted_risk=("predicted_risk", "mean"),
            observed_risk=(TARGET, "mean"),
        )
        .reset_index()
    )
    grouped["model"] = model_name
    grouped["subgroup"] = subgroup
    grouped["level"] = level
    grouped["absolute_calibration_error"] = (
        grouped["observed_risk"] - grouped["mean_predicted_risk"]
    ).abs()
    grouped["expected_calibration_error_contribution"] = (
        grouped["n"] / grouped["n"].sum() * grouped["absolute_calibration_error"]
    )
    return grouped[
        [
            "model",
            "subgroup",
            "level",
            "risk_bin",
            "n",
            "mean_predicted_risk",
            "observed_risk",
            "absolute_calibration_error",
            "expected_calibration_error_contribution",
        ]
    ]


def make_calibration_tables(predictions: pd.DataFrame) -> pd.DataFrame:
    tables = []
    for model_name in predictions["model"].unique():
        model_df = predictions[predictions["model"] == model_name]
        tables.append(calibration_bins(model_df, model_name))
        for subgroup in ["sex", "income_group"]:
            values = model_df[subgroup].astype("object").where(model_df[subgroup].notna(), "Missing")
            for level in values.unique():
                subset = model_df[values.eq(level)]
                if len(subset) >= 100 and subset[TARGET].nunique() == 2:
                    tables.append(calibration_bins(subset, model_name, subgroup, str(level)))
    return pd.concat([table for table in tables if not table.empty], ignore_index=True)


def plot_false_negative_rates(fnr_table: pd.DataFrame) -> None:
    plot_data = fnr_table[fnr_table["actual_positives"] >= 20].copy()
    for model_name, model_df in plot_data.groupby("model"):
        model_df = model_df.sort_values(["subgroup", "false_negative_rate"], ascending=[True, False])
        model_df["label"] = model_df["subgroup"] + ": " + model_df["level"]
        height = max(6, 0.35 * len(model_df))
        plt.figure(figsize=(10, height))
        sns.barplot(
            data=model_df,
            y="label",
            x="false_negative_rate",
            hue="subgroup",
            dodge=False,
        )
        plt.axvline(
            fnr_table.loc[fnr_table["model"].eq(model_name) & fnr_table["subgroup"].eq("overall"), "false_negative_rate"].mean()
            if "overall" in fnr_table["subgroup"].values
            else np.nan,
            color="black",
            linestyle="--",
            linewidth=1,
        )
        plt.xlabel("False negative rate among actual elevated-risk participants")
        plt.ylabel("")
        plt.title(f"False negative rate by subgroup: {model_name.replace('_', ' ')}")
        plt.xlim(0, min(1.0, max(0.05, model_df["false_negative_rate"].max() * 1.2)))
        plt.legend(title="Subgroup", loc="lower right")
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / f"false_negative_rate_by_subgroup_{model_name}.png", dpi=200)
        plt.close()


def plot_overall_calibration(calibration_table: pd.DataFrame) -> None:
    overall = calibration_table[calibration_table["subgroup"] == "overall"]
    plt.figure(figsize=(7, 6))
    for model_name, model_df in overall.groupby("model"):
        plt.plot(
            model_df["mean_predicted_risk"],
            model_df["observed_risk"],
            marker="o",
            label=model_name.replace("_", " "),
        )
    plt.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1, label="Perfect calibration")
    plt.xlabel("Mean predicted risk")
    plt.ylabel("Observed elevated-risk proportion")
    plt.title("Overall calibration by predicted-risk decile")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "calibration_overall.png", dpi=200)
    plt.close()


def plot_subgroup_calibration(calibration_table: pd.DataFrame) -> None:
    for model_name in calibration_table["model"].unique():
        for subgroup in ["sex", "income_group"]:
            plot_data = calibration_table[
                (calibration_table["model"] == model_name)
                & (calibration_table["subgroup"] == subgroup)
            ]
            if plot_data.empty:
                continue
            plt.figure(figsize=(7, 6))
            for level, level_df in plot_data.groupby("level"):
                plt.plot(
                    level_df["mean_predicted_risk"],
                    level_df["observed_risk"],
                    marker="o",
                    label=str(level),
                )
            plt.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
            plt.xlabel("Mean predicted risk")
            plt.ylabel("Observed elevated-risk proportion")
            plt.title(
                f"Calibration by {subgroup.replace('_', ' ')}: {model_name.replace('_', ' ')}"
            )
            plt.legend(title=subgroup.replace("_", " "))
            plt.tight_layout()
            plt.savefig(FIGURE_DIR / f"calibration_by_{subgroup}_{model_name}.png", dpi=200)
            plt.close()


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = prepare_dataframe()
    make_table_one(df).to_csv(TABLE_DIR / "descriptive_statistics.csv", index=False)

    model_df = df.dropna(subset=[TARGET]).copy()
    x = model_df[PREDICTORS]
    y = model_df[TARGET].astype(int)

    train_idx, test_idx = train_test_split(
        model_df.index, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    x_train = x.loc[train_idx]
    x_test = x.loc[test_idx]
    y_train = y.loc[train_idx]
    y_test = y.loc[test_idx]

    metrics = []
    prediction_frames = []
    for model_name, model in make_models().items():
        model.fit(x_train, y_train)
        y_prob = model.predict_proba(x_test)[:, 1]
        metrics.append(calculate_metrics(model_name, y_test, y_prob))

        predictions = model_df.loc[test_idx].copy()
        predictions["model"] = model_name
        predictions["predicted_risk"] = y_prob
        predictions["predicted_class"] = (y_prob >= THRESHOLD).astype(int)
        predictions["false_reassurance"] = (
            (predictions[TARGET] == 1) & (predictions["predicted_class"] == 0)
        ).astype(int)
        prediction_frames.append(predictions)

    metrics_table = pd.DataFrame(metrics)
    metrics_table.to_csv(TABLE_DIR / "model_performance.csv", index=False)

    predictions_all = pd.concat(prediction_frames, ignore_index=True)
    predictions_all.to_csv(PREDICTION_FILE, index=False)

    fnr_table = subgroup_false_negative_rates(predictions_all)
    fnr_table.to_csv(TABLE_DIR / "subgroup_false_negative_rates.csv", index=False)

    calibration_table = make_calibration_tables(predictions_all)
    calibration_table.to_csv(TABLE_DIR / "calibration_bins.csv", index=False)

    plot_false_negative_rates(fnr_table)
    plot_overall_calibration(calibration_table)
    plot_subgroup_calibration(calibration_table)

    print("Analysis complete.")
    print(f"Input rows: {len(df):,}")
    print(f"Test rows per model: {len(test_idx):,}")
    print("\nModel performance:")
    print(metrics_table.round(3).to_string(index=False))
    print("\nOutput folders:")
    print(f"Tables: {TABLE_DIR}")
    print(f"Figures: {FIGURE_DIR}")
    print(f"Predictions: {PREDICTION_FILE}")


if __name__ == "__main__":
    main()
