import pandas as pd
from pathlib import Path
from scipy.stats import linregress

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "lpri_assessment_progression.csv"
OUTPUT_FILE = PROCESSED_PATH / "lpri_trend_analysis.csv"


def load_data():
    df = pd.read_csv(INPUT_FILE)

    df["date"] = pd.to_numeric(df["date"], errors="coerce")
    df["assessment_percentile"] = pd.to_numeric(
        df["assessment_percentile"], errors="coerce"
    )

    df = df.dropna(
        subset=["unified_learner_id", "date", "assessment_percentile"]
    ).copy()

    df = df.sort_values(
        ["unified_learner_id", "date", "id_assessment"]
    )

    print("Valid chronological records:", len(df))

    return df


def calculate_trends(df):

    print("\nCalculating learner progression trends...")

    results = []

    for learner_id, group in df.groupby("unified_learner_id"):

        group = group.sort_values(["date", "id_assessment"])

        if len(group) < 3:
            continue

        # Use chronological order rather than calendar-day spacing.
        assessment_sequence = range(len(group))

        result = linregress(
            assessment_sequence,
            group["assessment_percentile"]
        )

        results.append({
            "unified_learner_id": learner_id,
            "assessment_count": len(group),
            "progression_slope": result.slope,
            "correlation": result.rvalue,
            "trend_p_value": result.pvalue
        })

    trend_df = pd.DataFrame(results)

    trend_df["trend_status"] = "NO_CLEAR_LINEAR_TREND"

    trend_df.loc[
        (trend_df["progression_slope"] > 0)
        & (trend_df["trend_p_value"] < 0.05),
        "trend_status"
    ] = "UPWARD_TREND"

    trend_df.loc[
        (trend_df["progression_slope"] < 0)
        & (trend_df["trend_p_value"] < 0.05),
        "trend_status"
    ] = "DOWNWARD_TREND"

    return trend_df


def analyse_results(trend_df):

    print("\n========== LPrI TREND ANALYSIS ==========")

    print("\nLearners with at least three assessments:")
    print(len(trend_df))

    print("\nTrend classification:")
    print(trend_df["trend_status"].value_counts())

    print("\nProgression slope statistics:")
    print(trend_df["progression_slope"].describe().round(3))

    print("\nTrend correlation statistics:")
    print(trend_df["correlation"].describe().round(3))


def save_results(trend_df):

    trend_df.to_csv(OUTPUT_FILE, index=False)

    print("\nTrend analysis saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    data = load_data()

    trend_results = calculate_trends(data)

    analyse_results(trend_results)

    save_results(trend_results)

    print("\nLPrI trend analysis completed successfully.")