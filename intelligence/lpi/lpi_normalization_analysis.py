import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH / "harmonized_assessment_performance.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lpi_normalization_analysis.csv"
)


# --------------------------------------------------
# 2. LOAD AND PREPARE DATA
# --------------------------------------------------

def load_assessment_data():

    assessment = pd.read_csv(INPUT_FILE)

    assessment["score"] = pd.to_numeric(
        assessment["score"], errors="coerce"
    )

    assessment = assessment.dropna(
        subset=[
            "score",
            "code_module",
            "code_presentation",
            "assessment_type"
        ]
    ).copy()

    print("Valid assessment records:", len(assessment))

    return assessment


# --------------------------------------------------
# 3. CALCULATE GROUP-RELATIVE PERCENTILE
# --------------------------------------------------

def calculate_percentile_scores(assessment):

    print("\nCalculating assessment-relative percentiles...")

    group_columns = [
        "code_module",
        "code_presentation",
        "assessment_type"
    ]

    assessment["relative_percentile"] = (
        assessment.groupby(group_columns)["score"]
        .rank(method="average", pct=True) * 100
    )

    print("Percentile scores calculated successfully.")

    return assessment


# --------------------------------------------------
# 4. COMPARE RAW AND NORMALIZED SCORES
# --------------------------------------------------

def compare_score_distributions(assessment):

    print("\n========== RAW SCORE VS NORMALIZED SCORE ==========")

    summary = (
        assessment.groupby("assessment_type")
        .agg(
            record_count=("score", "count"),
            raw_mean=("score", "mean"),
            raw_std=("score", "std"),
            percentile_mean=("relative_percentile", "mean"),
            percentile_std=("relative_percentile", "std")
        )
        .round(2)
    )

    print(summary)


# --------------------------------------------------
# 5. ANALYSE COURSE-PRESENTATION GROUPS
# --------------------------------------------------

def analyse_group_normalization(assessment):

    print("\n========== GROUP NORMALIZATION ANALYSIS ==========")

    summary = (
        assessment.groupby(
            [
                "code_module",
                "code_presentation",
                "assessment_type"
            ]
        )
        .agg(
            records=("score", "count"),
            raw_mean=("score", "mean"),
            percentile_mean=("relative_percentile", "mean"),
            percentile_std=("relative_percentile", "std")
        )
        .round(2)
        .reset_index()
    )

    print(summary.to_string(index=False))

    output_file = (
        PROCESSED_PATH / "lpi_group_normalization_summary.csv"
    )

    summary.to_csv(output_file, index=False)

    print("\nGroup summary saved to:")
    print(output_file)


# --------------------------------------------------
# 6. SAVE NORMALIZED ASSESSMENT DATA
# --------------------------------------------------

def save_normalized_data(assessment):

    columns_to_save = [
        "unified_learner_id",
        "id_student",
        "code_module",
        "code_presentation",
        "id_assessment",
        "assessment_type",
        "score",
        "weight",
        "relative_percentile"
    ]

    assessment[columns_to_save].to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nNormalized assessment data saved to:")
    print(OUTPUT_FILE)


# --------------------------------------------------
# 7. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    assessment = load_assessment_data()

    assessment = calculate_percentile_scores(assessment)

    compare_score_distributions(assessment)

    analyse_group_normalization(assessment)

    save_normalized_data(assessment)

    print("\nLPI normalization analysis completed successfully.")