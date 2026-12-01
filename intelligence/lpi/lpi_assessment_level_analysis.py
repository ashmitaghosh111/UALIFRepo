import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH / "harmonized_assessment_performance.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lpi_assessment_level_analysis.csv"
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


def analyse_assessment_groups(df):

    group_columns = [
        "code_module",
        "code_presentation",
        "id_assessment"
    ]

    summary = (
        df.groupby(group_columns)
        .agg(
            learner_records=("score", "count"),
            unique_learners=("id_student", "nunique"),
            assessment_type=("assessment_type", "first"),
            raw_mean=("score", "mean"),
            raw_std=("score", "std"),
            minimum_score=("score", "min"),
            maximum_score=("score", "max")
        )
        .reset_index()
    )

    summary["relative_percentile"] = (
        df.groupby(group_columns)["score"]
        .rank(method="average", pct=True)
        .groupby(
            [df[col] for col in group_columns]
        )
        .transform("mean")
        .values * 100
    ) if False else None

    print("\n========== ASSESSMENT GROUP ANALYSIS ==========")

    print("Total individual assessments:", len(summary))

    print("\nGroup size distribution:")

    print(
        summary["learner_records"]
        .describe()
        .round(2)
    )

    print("\nGroups with fewer than 30 records:")

    small_groups = summary[
        summary["learner_records"] < 30
    ]

    print(len(small_groups))

    print("\nSmall group examples:")

    print(small_groups.head(15).to_string(index=False))

    print("\nAssessment group size categories:")

    print(
        pd.cut(
            summary["learner_records"],
            bins=[0, 9, 29, 49, 99, float("inf")],
            labels=[
                "Below 10",
                "10-29",
                "30-49",
                "50-99",
                "100+"
            ]
        ).value_counts().sort_index()
    )

    output_file = (
        PROCESSED_PATH /
        "lpi_assessment_group_analysis.csv"
    )

    summary.to_csv(output_file, index=False)

    print("\nAssessment group report saved:")
    print(output_file)


if __name__ == "__main__":

    df = load_data()

    analyse_assessment_groups(df)

    print("\nAssessment-level analysis completed.")