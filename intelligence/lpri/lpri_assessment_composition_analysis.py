import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

ASSESSMENT_FILE = (
    PROCESSED_PATH / "harmonized_assessment_performance.csv"
)

ELIGIBILITY_FILE = (
    PROCESSED_PATH / "lpri_evidence_eligibility.csv"
)

OUTPUT_COVERAGE = (
    PROCESSED_PATH / "lpri_assessment_type_coverage.csv"
)

OUTPUT_COMPARISON = (
    PROCESSED_PATH / "lpri_assessment_composition_comparison.csv"
)


def analyze_assessment_composition():

    assessment = pd.read_csv(ASSESSMENT_FILE)
    eligibility = pd.read_csv(ELIGIBILITY_FILE)

    # Retain records with valid assessment scores.
    assessment = assessment.dropna(subset=["score"]).copy()

    # Count distinct assessment types for each learner context.
    type_coverage = (
        assessment.groupby("unified_learner_id")
        .agg(
            total_assessments=("id_assessment", "nunique"),
            assessment_type_count=("assessment_type", "nunique")
        )
        .reset_index()
    )

    # Count submissions by assessment type.
    type_counts = (
        assessment.pivot_table(
            index="unified_learner_id",
            columns="assessment_type",
            values="id_assessment",
            aggfunc="nunique",
            fill_value=0
        )
        .reset_index()
    )

    type_coverage = type_coverage.merge(
        type_counts,
        on="unified_learner_id",
        how="left",
        validate="one_to_one"
    )

    for column in ["TMA", "CMA", "Exam"]:
        if column not in type_coverage.columns:
            type_coverage[column] = 0

    # Identify assessment-type combinations.
    def classify_types(row):

        types = []

        for assessment_type in ["TMA", "CMA", "Exam"]:
            if row[assessment_type] > 0:
                types.append(assessment_type)

        return " + ".join(types) if types else "NO_ASSESSMENT_TYPE"

    type_coverage["assessment_type_combination"] = (
        type_coverage.apply(classify_types, axis=1)
    )

    # Integrate evidence eligibility.
    combined = eligibility.merge(
        type_coverage,
        on="unified_learner_id",
        how="left",
        validate="one_to_one"
    )

    combined["assessment_type_count"] = (
        combined["assessment_type_count"].fillna(0)
    )

    combined["assessment_type_combination"] = (
        combined["assessment_type_combination"]
        .fillna("NO_VALID_SCORED_ASSESSMENTS")
    )

    # Save learner-level coverage.
    type_coverage.to_csv(
        OUTPUT_COVERAGE,
        index=False
    )

    # Overall assessment composition.
    print("\nASSESSMENT TYPE COVERAGE")

    print(
        combined["assessment_type_combination"]
        .value_counts()
        .to_string()
    )

    print("\nNUMBER OF DISTINCT ASSESSMENT TYPES")

    print(
        combined["assessment_type_count"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # Compare composition across evidence groups.
    combined["evidence_group"] = pd.cut(
        combined["distinct_dates"],
        bins=[0, 2, 5, 8, float("inf")],
        labels=[
            "LOW_1_TO_2_DATES",
            "MODERATE_3_TO_5_DATES",
            "GOOD_6_TO_8_DATES",
            "HIGH_MORE_THAN_8_DATES"
        ]
    )

    comparison = (
        combined.groupby(
            ["evidence_group", "assessment_type_combination"],
            observed=False
        )
        .size()
        .reset_index(name="learner_contexts")
    )

    comparison["percentage_within_evidence_group"] = (
        comparison.groupby("evidence_group")["learner_contexts"]
        .transform(
            lambda values: values / values.sum() * 100
        )
    )

    print("\nASSESSMENT COMPOSITION BY EVIDENCE GROUP")

    print(
        comparison.round(2).to_string(index=False)
    )

    comparison.to_csv(
        OUTPUT_COMPARISON,
        index=False
    )

    print("\nFiles saved:")
    print(OUTPUT_COVERAGE)
    print(OUTPUT_COMPARISON)


if __name__ == "__main__":

    analyze_assessment_composition()

    print("\nAssessment composition analysis completed.")
