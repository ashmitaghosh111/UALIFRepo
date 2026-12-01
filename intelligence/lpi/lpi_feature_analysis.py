import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

OUTPUT_FILE = PROCESSED_PATH / "lpi_feature_analysis.csv"


# --------------------------------------------------
# 2. LOAD ASSESSMENT DATA
# --------------------------------------------------

def load_assessment_data():

    file_path = PROCESSED_PATH / "harmonized_assessment_performance.csv"

    assessment = pd.read_csv(file_path)

    print("Assessment dataset loaded successfully.")
    print("Total assessment records:", len(assessment))

    return assessment


# --------------------------------------------------
# 3. PREPARE VALID ASSESSMENT RECORDS
# --------------------------------------------------

def prepare_assessment_data(assessment):

    valid_assessment = assessment[
        assessment["score"].notna()
    ].copy()

    print("\nValid assessment records:", len(valid_assessment))
    print("Missing assessment records:", assessment["score"].isna().sum())

    return valid_assessment


# --------------------------------------------------
# 4. CALCULATE LEARNER-LEVEL PERFORMANCE FEATURES
# --------------------------------------------------

def calculate_lpi_features(assessment):

    print("\nCalculating learner performance features...")

    grouped = assessment.groupby("unified_learner_id")

    lpi_features = grouped.agg(

        total_assessments=("score", "count"),

        average_score=("score", "mean"),

        highest_score=("score", "max"),

        lowest_score=("score", "min"),

        score_std=("score", "std"),

        total_assessment_weight=("weight", "sum"),

        average_assessment_weight=("weight", "mean"),

        total_assessment_types=("assessment_type", "nunique")

    ).reset_index()

    lpi_features["score_range"] = (
        lpi_features["highest_score"]
        - lpi_features["lowest_score"]
    )

    lpi_features["score_std"] = (
        lpi_features["score_std"].fillna(0)
    )

    print("LPI features calculated successfully.")

    return lpi_features


# --------------------------------------------------
# 5. GENERATE PERFORMANCE SUMMARY
# --------------------------------------------------

def generate_lpi_summary(lpi_features):

    print("\n========== LPI FEATURE SUMMARY ==========")

    print(
        lpi_features[
            [
                "total_assessments",
                "average_score",
                "highest_score",
                "lowest_score",
                "score_std",
                "score_range"
            ]
        ].describe().round(2)
    )

    print("\nLearner contexts with assessment evidence:",
          len(lpi_features))

    print("\nAssessment type coverage:")
    print(lpi_features["total_assessment_types"].value_counts())


# --------------------------------------------------
# 6. SAVE FEATURE DATASET
# --------------------------------------------------

def save_lpi_features(lpi_features):

    lpi_features.to_csv(OUTPUT_FILE, index=False)

    print("\nLPI feature dataset saved successfully:")
    print(OUTPUT_FILE)


# --------------------------------------------------
# 7. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    assessment = load_assessment_data()

    valid_assessment = prepare_assessment_data(assessment)

    lpi_features = calculate_lpi_features(valid_assessment)

    generate_lpi_summary(lpi_features)

    save_lpi_features(lpi_features)

    print("\nLPI feature analysis completed successfully.")