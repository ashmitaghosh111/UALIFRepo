import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "lpri_assessment_progression.csv"
OUTPUT_FILE = PROCESSED_PATH / "lpri_temporal_evidence_analysis.csv"


def load_data():
    df = pd.read_csv(INPUT_FILE)

    df["date"] = pd.to_numeric(df["date"], errors="coerce")

    df = df.dropna(
        subset=[
            "unified_learner_id",
            "date",
            "assessment_percentile"
        ]
    ).copy()

    return df


def analyse_temporal_evidence(df):

    print("Total chronological assessment records:", len(df))

    # Count assessments completed by each learner on each date
    learner_date = (
        df.groupby(["unified_learner_id", "date"])
        .agg(
            assessments_on_date=("id_assessment", "nunique"),
            mean_percentile=("assessment_percentile", "mean"),
            assessment_percentile_std=("assessment_percentile", "std")
        )
        .reset_index()
    )

    print("\nLearner-date records:", len(learner_date))

    print("\nAssessments per learner-date distribution:")
    print(
        learner_date["assessments_on_date"]
        .value_counts()
        .sort_index()
    )

    multiple_assessments = learner_date[
        learner_date["assessments_on_date"] > 1
    ]

    print("\nLearner-date groups with multiple assessments:")
    print(len(multiple_assessments))

    print("\nPercentage of learner-date groups with multiple assessments:")
    print(
        round(
            len(multiple_assessments) / len(learner_date) * 100,
            2
        ),
        "%"
    )

    # Count distinct dates per learner context
    temporal_summary = (
        learner_date.groupby("unified_learner_id")
        .agg(
            distinct_assessment_dates=("date", "nunique"),
            total_assessments=("assessments_on_date", "sum"),
            dates_with_multiple_assessments=(
                "assessments_on_date",
                lambda x: (x > 1).sum()
            )
        )
        .reset_index()
    )

    temporal_summary["temporal_evidence_status"] = pd.cut(
        temporal_summary["distinct_assessment_dates"],
        bins=[0, 1, 2, 4, 7, float("inf")],
        labels=[
            "ONE_DATE",
            "TWO_DATES",
            "THREE_TO_FIVE_DATES",
            "SIX_TO_EIGHT_DATES",
            "MORE_THAN_EIGHT_DATES"
        ]
    )

    print("\nDistinct-date evidence distribution:")
    print(
        temporal_summary["temporal_evidence_status"]
        .value_counts()
        .sort_index()
    )

    print("\nContexts with at least three distinct dates:")
    print(
        (temporal_summary["distinct_assessment_dates"] >= 3).sum()
    )

    print("\nContexts with at least five distinct dates:")
    print(
        (temporal_summary["distinct_assessment_dates"] >= 5).sum()
    )

    return temporal_summary


if __name__ == "__main__":

    data = load_data()

    result = analyse_temporal_evidence(data)

    result.to_csv(OUTPUT_FILE, index=False)

    print("\nTemporal evidence analysis saved:")
    print(OUTPUT_FILE)

    print("\nTemporal evidence analysis completed successfully.")