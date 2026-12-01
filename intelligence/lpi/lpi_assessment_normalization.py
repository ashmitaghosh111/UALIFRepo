import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH / "harmonized_assessment_performance.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lpi_assessment_normalized_scores.csv"
)


def load_data():

    df = pd.read_csv(INPUT_FILE)

    df["score"] = pd.to_numeric(
        df["score"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "score",
            "code_module",
            "code_presentation",
            "id_assessment"
        ]
    ).copy()

    print("Valid assessment records:", len(df))

    return df


def calculate_assessment_percentiles(df):

    print("\nCalculating individual assessment percentiles...")

    group_columns = [
        "code_module",
        "code_presentation",
        "id_assessment"
    ]

    df["assessment_percentile"] = (
        df.groupby(group_columns)["score"]
        .rank(method="average", pct=True) * 100
    )

    print("Assessment-level percentiles calculated.")

    return df


def compare_distributions(df):

    print("\n========== RAW VS NORMALIZED PERFORMANCE ==========")

    summary = (
        df.groupby("assessment_type")
        .agg(
            records=("score", "count"),
            raw_mean=("score", "mean"),
            raw_std=("score", "std"),
            percentile_mean=("assessment_percentile", "mean"),
            percentile_std=("assessment_percentile", "std")
        )
        .round(2)
    )

    print(summary)

    output_file = (
        PROCESSED_PATH /
        "lpi_assessment_normalization_comparison.csv"
    )

    summary.to_csv(output_file)

    print("\nComparison report saved:")
    print(output_file)


def analyse_assessment_variation(df):

    print("\n========== ASSESSMENT-LEVEL VARIATION ==========")

    summary = (
        df.groupby(
            ["code_module", "code_presentation", "id_assessment"]
        )
        .agg(
            records=("score", "count"),
            raw_mean=("score", "mean"),
            raw_std=("score", "std"),
            percentile_mean=("assessment_percentile", "mean"),
            percentile_std=("assessment_percentile", "std")
        )
        .reset_index()
        .round(2)
    )

    print("\nAssessment groups:", len(summary))

    print("\nRaw score mean range:")
    print(
        summary["raw_mean"].min(),
        "to",
        summary["raw_mean"].max()
    )

    print("\nPercentile mean range:")
    print(
        summary["percentile_mean"].min(),
        "to",
        summary["percentile_mean"].max()
    )

    output_file = (
        PROCESSED_PATH /
        "lpi_assessment_level_summary.csv"
    )

    summary.to_csv(output_file, index=False)

    print("\nAssessment-level summary saved:")
    print(output_file)


def save_normalized_data(df):

    columns = [
        "unified_learner_id",
        "id_student",
        "code_module",
        "code_presentation",
        "id_assessment",
        "assessment_type",
        "score",
        "weight",
        "assessment_percentile"
    ]

    df[columns].to_csv(OUTPUT_FILE, index=False)

    print("\nNormalized dataset saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    df = load_data()

    df = calculate_assessment_percentiles(df)

    compare_distributions(df)

    analyse_assessment_variation(df)

    save_normalized_data(df)

    print("\nAssessment-level normalization completed successfully.")