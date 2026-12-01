import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "harmonized_assessment_performance.csv"


def analyse_weights():

    df = pd.read_csv(INPUT_FILE)

    df["score"] = pd.to_numeric(
        df["score"], errors="coerce"
    )

    df["weight"] = pd.to_numeric(
        df["weight"], errors="coerce"
    )

    print("Total assessment records:", len(df))

    print("\n========== WEIGHT DISTRIBUTION ==========")

    print(
        df["weight"]
        .describe()
        .round(2)
    )

    print("\n========== WEIGHT BY ASSESSMENT TYPE ==========")

    type_summary = (
        df.groupby("assessment_type")
        .agg(
            records=("weight", "count"),
            unique_assessments=("id_assessment", "nunique"),
            average_weight=("weight", "mean"),
            minimum_weight=("weight", "min"),
            maximum_weight=("weight", "max"),
            zero_weight_records=(
                "weight",
                lambda x: (x == 0).sum()
            )
        )
        .round(2)
    )

    print(type_summary)

    print("\n========== ASSESSMENT-LEVEL WEIGHTS ==========")

    assessment_summary = (
        df.groupby(
            [
                "code_module",
                "code_presentation",
                "id_assessment",
                "assessment_type"
            ]
        )
        .agg(
            weight=("weight", "first"),
            weight_variations=("weight", "nunique"),
            learner_records=("id_student", "count"),
            average_score=("score", "mean")
        )
        .reset_index()
        .round(2)
    )

    print("\nWeight variation across assessment records:")

    print(
        assessment_summary["weight_variations"]
        .value_counts()
        .sort_index()
    )

    print("\nAssessments with zero weight:")

    print(
        len(assessment_summary[
            assessment_summary["weight"] == 0
        ])
    )

    print("\nAssessment-level weight examples:")

    print(
        assessment_summary.head(20).to_string(index=False)
    )

    output_file = (
        PROCESSED_PATH /
        "lpi_assessment_weight_analysis.csv"
    )

    assessment_summary.to_csv(output_file, index=False)

    print("\nReport saved:")
    print(output_file)


if __name__ == "__main__":

    analyse_weights()

    print("\nWeight analysis completed successfully.")