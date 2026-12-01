import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "lpri_assessment_progression.csv"

OUTPUT_FILE = (
    PROCESSED_PATH / "lpri_date_level_features.csv"
)


def load_data():

    df = pd.read_csv(INPUT_FILE)

    df["date"] = pd.to_numeric(
        df["date"], errors="coerce"
    )

    df["assessment_percentile"] = pd.to_numeric(
        df["assessment_percentile"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "unified_learner_id",
            "date",
            "assessment_percentile"
        ]
    ).copy()

    return df


def create_date_level_features(df):

    print("Creating date-level learner performance...")

    # Aggregate multiple assessments completed on the same date
    date_level = (
        df.groupby(
            ["unified_learner_id", "date"]
        )
        .agg(
            mean_percentile=(
                "assessment_percentile", "mean"
            ),
            median_percentile=(
                "assessment_percentile", "median"
            ),
            assessment_count=(
                "id_assessment", "nunique"
            )
        )
        .reset_index()
    )

    # Sort observations chronologically
    date_level = date_level.sort_values(
        ["unified_learner_id", "date"]
    )

    grouped = date_level.groupby("unified_learner_id")

    # Previous date's average percentile
    date_level["previous_percentile"] = (
        grouped["mean_percentile"].shift(1)
    )

    # Change in relative performance between distinct dates
    date_level["progression_change"] = (
        date_level["mean_percentile"]
        - date_level["previous_percentile"]
    )

    date_level["progression_status"] = "BASELINE"

    date_level.loc[
        date_level["progression_change"] > 0,
        "progression_status"
    ] = "IMPROVED"

    date_level.loc[
        date_level["progression_change"] < 0,
        "progression_status"
    ] = "DECLINED"

    date_level.loc[
        date_level["progression_change"] == 0,
        "progression_status"
    ] = "UNCHANGED"

    print("\nDate-level records:", len(date_level))

    print("\nProgression status distribution:")

    print(
        date_level["progression_status"]
        .value_counts()
    )

    return date_level


def generate_learner_summary(date_level):

    print("\nGenerating learner-level progression summary...")

    summary = (
        date_level.groupby("unified_learner_id")
        .agg(
            distinct_dates=("date", "nunique"),
            total_assessments=("assessment_count", "sum"),
            first_percentile=("mean_percentile", "first"),
            last_percentile=("mean_percentile", "last"),
            average_percentile=("mean_percentile", "mean"),
            percentile_std=("mean_percentile", "std"),
            improvement_count=(
                "progression_status",
                lambda x: (x == "IMPROVED").sum()
            ),
            decline_count=(
                "progression_status",
                lambda x: (x == "DECLINED").sum()
            ),
            unchanged_count=(
                "progression_status",
                lambda x: (x == "UNCHANGED").sum()
            )
        )
        .reset_index()
    )

    summary["net_progression_change"] = (
        summary["last_percentile"]
        - summary["first_percentile"]
    )

    summary["transition_count"] = (
        summary["distinct_dates"] - 1
    )

    summary["evidence_status"] = "INSUFFICIENT_EVIDENCE"

    summary.loc[
        summary["distinct_dates"] >= 3,
        "evidence_status"
    ] = "EXPLORATORY_EVIDENCE_AVAILABLE"

    print("\nLearner contexts:", len(summary))

    print("\nEvidence status distribution:")
    print(summary["evidence_status"].value_counts())

    print("\nNet progression statistics:")
    print(
        summary["net_progression_change"]
        .describe()
        .round(2)
    )

    return summary


if __name__ == "__main__":

    data = load_data()

    date_level = create_date_level_features(data)

    summary = generate_learner_summary(date_level)

    date_level.to_csv(
        OUTPUT_FILE,
        index=False
    )

    summary.to_csv(
        PROCESSED_PATH / "lpri_date_level_summary.csv",
        index=False
    )

    print("\nSaved date-level progression features:")
    print(OUTPUT_FILE)

    print("\nSaved learner-level progression summary:")
    print(PROCESSED_PATH / "lpri_date_level_summary.csv")

    print("\nDate-level progression feature engineering completed.")