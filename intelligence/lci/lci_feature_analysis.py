import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH / "harmonized_assessment_performance.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lci_feature_analysis.csv"
)


def load_data():

    df = pd.read_csv(INPUT_FILE)

    df["score"] = pd.to_numeric(
        df["score"], errors="coerce"
    )

    df = df.dropna(
        subset=["score", "unified_learner_id"]
    ).copy()

    print("Valid assessment records:", len(df))

    return df


def calculate_consistency_features(df):

    print("\nCalculating learner performance variability...")

    summary = (
        df.groupby("unified_learner_id")
        .agg(
            assessment_count=("score", "count"),
            average_score=("score", "mean"),
            score_std=("score", "std"),
            minimum_score=("score", "min"),
            maximum_score=("score", "max"),
            score_range=("score", lambda x: x.max() - x.min())
        )
        .reset_index()
    )

    summary["evidence_status"] = summary[
        "assessment_count"
    ].apply(
        lambda x: "SUFFICIENT_FOR_VARIABILITY_ANALYSIS"
        if x >= 2
        else "INSUFFICIENT_EVIDENCE"
    )

    summary["score_std_status"] = summary[
        "score_std"
    ].notna().map({
        True: "CALCULATED",
        False: "NOT_CALCULABLE"
    })

    return summary


def analyse_variability(summary):

    print("\n========== PERFORMANCE CONSISTENCY ANALYSIS ==========")

    print("\nLearner contexts:", len(summary))

    print("\nAssessment count distribution:")

    print(
        summary["assessment_count"]
        .describe()
        .round(2)
    )

    print("\nScore variability distribution:")

    print(
        summary["score_std"]
        .describe()
        .round(2)
    )

    print("\nEvidence status:")

    print(
        summary["evidence_status"]
        .value_counts()
    )

    print("\nScore variability status:")

    print(
        summary["score_std_status"]
        .value_counts()
    )

    print("\nPerformance variability by assessment count:")

    print(
        summary.groupby(
            pd.cut(
                summary["assessment_count"],
                bins=[0, 1, 3, 5, 10, float("inf")],
                labels=[
                    "1 assessment",
                    "2-3 assessments",
                    "4-5 assessments",
                    "6-10 assessments",
                    "Above 10"
                ]
            ),
            observed=False
        )["score_std"]
        .agg(["count", "mean", "median"])
        .round(2)
    )


def save_results(summary):

    summary.to_csv(OUTPUT_FILE, index=False)

    print("\nConsistency analysis saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    df = load_data()

    summary = calculate_consistency_features(df)

    analyse_variability(summary)

    save_results(summary)

    print("\nLCI feature analysis completed successfully.")