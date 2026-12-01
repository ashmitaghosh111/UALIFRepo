import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "lpri_assessment_progression.csv"

OUTPUT_FILE = PROCESSED_PATH / "lpri_evidence_analysis.csv"


def load_data():

    df = pd.read_csv(INPUT_FILE)

    df["date"] = pd.to_numeric(df["date"], errors="coerce")

    df = df.dropna(
        subset=["unified_learner_id", "date", "assessment_percentile"]
    ).copy()

    print("Valid chronological assessment records:", len(df))

    return df


def analyse_evidence(df):

    print("\nAnalysing learner evidence availability...")

    summary = (
        df.groupby("unified_learner_id")
        .agg(
            assessment_count=("assessment_percentile", "count"),
            distinct_assessment_dates=("date", "nunique"),
            first_date=("date", "min"),
            last_date=("date", "max")
        )
        .reset_index()
    )

    summary["transition_count"] = summary["assessment_count"] - 1

    summary["evidence_category"] = pd.cut(
        summary["assessment_count"],
        bins=[0, 1, 2, 4, 7, float("inf")],
        labels=[
            "ONE_ASSESSMENT",
            "TWO_ASSESSMENTS",
            "THREE_TO_FIVE",
            "SIX_TO_EIGHT",
            "MORE_THAN_EIGHT"
        ]
    )

    print("\nAssessment evidence distribution:")

    print(
        summary["evidence_category"]
        .value_counts()
        .sort_index()
    )

    print("\nAssessment count statistics:")

    print(summary["assessment_count"].describe().round(2))

    print("\nDistinct assessment dates statistics:")

    print(summary["distinct_assessment_dates"].describe().round(2))

    print("\nLearner contexts with at least three assessments:")

    print((summary["assessment_count"] >= 3).sum())

    print("\nLearner contexts with at least five assessments:")

    print((summary["assessment_count"] >= 5).sum())

    return summary


def save_results(summary):

    summary.to_csv(OUTPUT_FILE, index=False)

    print("\nEvidence analysis saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    data = load_data()

    evidence_summary = analyse_evidence(data)

    save_results(evidence_summary)

    print("\nLPrI evidence analysis completed successfully.")