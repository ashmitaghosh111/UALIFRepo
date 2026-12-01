import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH / "lpi_assessment_normalized_scores.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lpi_method_comparison.csv"
)


def load_data():

    df = pd.read_csv(INPUT_FILE)

    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce")

    df = df.dropna(
        subset=["score", "assessment_percentile", "unified_learner_id"]
    ).copy()

    print("Valid assessment records:", len(df))

    return df


def calculate_candidate_indices(df):

    print("\nCalculating candidate LPI methods...")

    grouped = df.groupby("unified_learner_id")

    simple_average = grouped["score"].mean().rename(
        "simple_average"
    )

    relative_average = grouped["assessment_percentile"].mean().rename(
        "relative_performance_average"
    )

    df["weighted_score"] = df["score"] * df["weight"]

    weighted_data = (
        df[df["weight"] > 0]
        .groupby("unified_learner_id")
        .agg(
            weighted_score_sum=("weighted_score", "sum"),
            total_positive_weight=("weight", "sum")
        )
    )

    weighted_data["weight_adjusted_average"] = (
        weighted_data["weighted_score_sum"] /
        weighted_data["total_positive_weight"]
    )

    result = pd.concat(
        [
            simple_average,
            relative_average,
            weighted_data["weight_adjusted_average"]
        ],
        axis=1
    ).reset_index()

    result["weighted_evidence_status"] = (
        result["weight_adjusted_average"]
        .notna()
        .map({
            True: "AVAILABLE",
            False: "NO_POSITIVE_WEIGHT_EVIDENCE"
        })
    )

    print("Learner contexts analysed:", len(result))

    return result


def compare_methods(result):

    print("\n========== CANDIDATE LPI COMPARISON ==========")

    methods = [
        "simple_average",
        "weight_adjusted_average",
        "relative_performance_average"
    ]

    print("\nDescriptive statistics:")

    print(
        result[methods]
        .describe()
        .round(2)
    )

    print("\nCorrelation between methods:")

    print(
        result[methods]
        .corr(method="spearman")
        .round(3)
    )

    print("\nWeighted evidence availability:")

    print(
        result["weighted_evidence_status"]
        .value_counts()
    )

    print("\nMissing values by method:")

    print(result[methods].isna().sum())


def save_results(result):

    result.to_csv(OUTPUT_FILE, index=False)

    print("\nComparison dataset saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    df = load_data()

    result = calculate_candidate_indices(df)

    compare_methods(result)

    save_results(result)

    print("\nLPI method comparison completed successfully.")