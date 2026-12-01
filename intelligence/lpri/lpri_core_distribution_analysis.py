import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH / "lpri_evidence_eligibility.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lpri_core_distribution_summary.csv"
)


def analyse_distributions():

    df = pd.read_csv(INPUT_FILE)

    features = [
        "net_progression_change",
        "improvement_percentage",
        "progression_slope_per_day",
        "average_absolute_change",
        "distinct_dates"
    ]

    print("Analysing core LPrI feature distributions...")

    summary = df[features].describe(
        percentiles=[0.05, 0.25, 0.50, 0.75, 0.95]
    ).T

    summary["missing_values"] = df[features].isna().sum()

    summary["missing_percentage"] = (
        summary["missing_values"] / len(df) * 100
    )

    summary["skewness"] = df[features].skew()

    print("\nFeature distribution summary:")
    print(summary.round(3).to_string())

    print("\nPotential extreme values:")

    for feature in features:

        series = df[feature].dropna()

        if len(series) == 0:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = (
            (series < lower_bound)
            | (series > upper_bound)
        ).sum()

        print(
            f"{feature}: {outliers} potential statistical outliers"
        )

    summary.to_csv(OUTPUT_FILE)

    print("\nDistribution analysis saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    analyse_distributions()

    print("\nLPrI core distribution analysis completed.")