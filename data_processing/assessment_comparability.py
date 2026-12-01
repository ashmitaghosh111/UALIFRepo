import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"


# --------------------------------------------------
# 2. LOAD ASSESSMENT DATA
# --------------------------------------------------

def load_assessment_data():

    file_path = (
        PROCESSED_PATH / "harmonized_assessment_performance.csv"
    )

    assessment = pd.read_csv(file_path)

    assessment["score"] = pd.to_numeric(
        assessment["score"], errors="coerce"
    )

    assessment["weight"] = pd.to_numeric(
        assessment["weight"], errors="coerce"
    )

    assessment = assessment.dropna(
        subset=["score", "assessment_type"]
    ).copy()

    print("Assessment records loaded:", len(assessment))

    return assessment


# --------------------------------------------------
# 3. COMPARE ASSESSMENT TYPES
# --------------------------------------------------

def analyse_assessment_types(assessment):

    print("\n========== ASSESSMENT TYPE COMPARISON ==========")

    summary = (
        assessment.groupby("assessment_type")["score"]
        .agg(
            records="count",
            mean="mean",
            median="median",
            std="std",
            minimum="min",
            maximum="max"
        )
        .round(2)
    )

    print(summary)


# --------------------------------------------------
# 4. COMPARE COURSE PRESENTATIONS
# --------------------------------------------------

def analyse_course_presentations(assessment):

    print("\n========== COURSE PRESENTATION COMPARISON ==========")

    summary = (
        assessment.groupby(
            ["code_module", "code_presentation", "assessment_type"]
        )
        .agg(
            records=("score", "count"),
            average_score=("score", "mean"),
            median_score=("score", "median"),
            score_std=("score", "std")
        )
        .round(2)
        .reset_index()
    )

    print(summary.to_string(index=False))

    output_file = (
        PROCESSED_PATH / "assessment_presentation_comparison.csv"
    )

    summary.to_csv(output_file, index=False)

    print("\nPresentation comparison saved to:")
    print(output_file)


# --------------------------------------------------
# 5. EXAMINE ASSESSMENT WEIGHTS
# --------------------------------------------------

def analyse_assessment_weights(assessment):

    print("\n========== ASSESSMENT WEIGHT COMPARISON ==========")

    summary = (
        assessment.groupby(
            ["code_module", "code_presentation", "assessment_type"]
        )
        .agg(
            assessment_count=("id_assessment", "nunique"),
            average_weight=("weight", "mean"),
            minimum_weight=("weight", "min"),
            maximum_weight=("weight", "max")
        )
        .round(2)
        .reset_index()
    )

    print(summary.to_string(index=False))

    output_file = (
        PROCESSED_PATH / "assessment_weight_comparison.csv"
    )

    summary.to_csv(output_file, index=False)

    print("\nWeight comparison saved to:")
    print(output_file)


# --------------------------------------------------
# 6. CHECK SCORE DISTRIBUTION BY TYPE
# --------------------------------------------------

def analyse_score_distribution(assessment):

    print("\n========== SCORE DISTRIBUTION BY TYPE ==========")

    for assessment_type, group in assessment.groupby(
        "assessment_type"
    ):

        print(f"\n{assessment_type}")

        print(
            group["score"]
            .quantile([0.10, 0.25, 0.50, 0.75, 0.90])
            .round(2)
        )


# --------------------------------------------------
# 7. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    assessment = load_assessment_data()

    analyse_assessment_types(assessment)

    analyse_course_presentations(assessment)

    analyse_assessment_weights(assessment)

    analyse_score_distribution(assessment)

    print("\nAssessment comparability analysis completed.")