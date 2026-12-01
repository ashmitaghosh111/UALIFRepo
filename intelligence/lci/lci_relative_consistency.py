import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH / "lpi_assessment_normalized_scores.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lci_relative_consistency.csv"
)


def load_data():

    df = pd.read_csv(INPUT_FILE)

    df["score"] = pd.to_numeric(
        df["score"], errors="coerce"
    )

    df["assessment_percentile"] = pd.to_numeric(
        df["assessment_percentile"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "unified_learner_id",
            "score",
            "assessment_percentile"
        ]
    ).copy()

    print("Valid assessment records:", len(df))

    return df


def calculate_relative_consistency(df):

    print("\nCalculating relative performance consistency...")

    summary = (
        df.groupby("unified_learner_id")
        .agg(
            assessment_count=("score", "count"),
            raw_score_std=("score", "std"),
            relative_score_mean=("assessment_percentile", "mean"),
            relative_score_std=("assessment_percentile", "std"),
            relative_score_min=("assessment_percentile", "min"),
            relative_score_max=("assessment_percentile", "max")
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

    return summary


def analyse_results(summary):

    print("\n========== RAW VS RELATIVE VARIABILITY ==========")

    print("\nRaw score variability:")

    print(
        summary["raw_score_std"]
        .describe()
        .round(2)
    )

    print("\nRelative performance variability:")

    print(
        summary["relative_score_std"]
        .describe()
        .round(2)
    )

    print("\nEvidence availability:")

    print(
        summary["evidence_status"]
        .value_counts()
    )

    print("\nCorrelation between raw and relative variability:")

    print(
        summary[
            ["raw_score_std", "relative_score_std"]
        ]
        .corr(method="spearman")
        .round(3)
    )


def save_results(summary):

    summary.to_csv(OUTPUT_FILE, index=False)

    print("\nRelative consistency report saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    df = load_data()

    summary = calculate_relative_consistency(df)

    analyse_results(summary)

    save_results(summary)

    print("\nRelative consistency analysis completed successfully.")