import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import linregress

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "lpri_date_level_features.csv"

OUTPUT_FILE = (
    PROCESSED_PATH / "lpri_date_trend_analysis.csv"
)


def load_data():

    df = pd.read_csv(INPUT_FILE)

    df["date"] = pd.to_numeric(df["date"], errors="coerce")

    df["mean_percentile"] = pd.to_numeric(
        df["mean_percentile"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "unified_learner_id",
            "date",
            "mean_percentile"
        ]
    )

    return df


def calculate_trends(df):

    print("Calculating date-based progression trends...")

    results = []

    for learner_id, group in df.groupby("unified_learner_id"):

        group = group.sort_values("date")

        # Require at least three distinct dates
        if group["date"].nunique() < 3:
            continue

        x = group["date"].to_numpy(dtype=float)
        y = group["mean_percentile"].to_numpy(dtype=float)

        result = linregress(x, y)

        results.append({
            "unified_learner_id": learner_id,
            "observation_count": len(group),
            "first_date": x.min(),
            "last_date": x.max(),
            "time_span_days": x.max() - x.min(),
            "progression_slope_per_day": result.slope,
            "trend_correlation": result.rvalue,
            "trend_p_value": result.pvalue,
            "r_squared": result.rvalue ** 2
        })

    trend_df = pd.DataFrame(results)

    # Exploratory trend classification
    trend_df["trend_status"] = "NO_CLEAR_LINEAR_TREND"

    trend_df.loc[
        (trend_df["progression_slope_per_day"] > 0)
        & (trend_df["trend_p_value"] < 0.05),
        "trend_status"
    ] = "UPWARD_TREND"

    trend_df.loc[
        (trend_df["progression_slope_per_day"] < 0)
        & (trend_df["trend_p_value"] < 0.05),
        "trend_status"
    ] = "DOWNWARD_TREND"

    print("\nLearner contexts analysed:", len(trend_df))

    print("\nTrend classification:")
    print(trend_df["trend_status"].value_counts())

    print("\nProgression slope statistics:")
    print(
        trend_df["progression_slope_per_day"]
        .describe()
        .round(4)
    )

    print("\nR-squared statistics:")
    print(
        trend_df["r_squared"]
        .describe()
        .round(4)
    )

    return trend_df


if __name__ == "__main__":

    data = load_data()

    trends = calculate_trends(data)

    trends.to_csv(OUTPUT_FILE, index=False)

    print("\nDate-based trend analysis saved:")
    print(OUTPUT_FILE)

    print("\nDate-based trend analysis completed successfully.")