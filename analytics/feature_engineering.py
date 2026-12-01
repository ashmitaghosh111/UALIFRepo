import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. DEFINE PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

# --------------------------------------------------
# 2. LOAD PROCESSED DATASETS
# --------------------------------------------------

def load_processed_data():

    print("\nLoading UALIF processed datasets...")

    assessment = pd.read_csv(
        PROCESSED_PATH / "harmonized_assessment_performance.csv"
    )

    engagement = pd.read_csv(
        PROCESSED_PATH / "harmonized_vle_engagement.csv"
    )

    profile = pd.read_csv(
        PROCESSED_PATH / "unified_learner_profile.csv"
    )

    print("Datasets loaded successfully.")

    return assessment, engagement, profile


# --------------------------------------------------
# 3. ANALYSE ASSESSMENT SCORE DISTRIBUTION
# --------------------------------------------------

def analyse_assessment_performance(assessment):

    print("\n========== ASSESSMENT PERFORMANCE ANALYSIS ==========")

    valid_scores = assessment["score"].dropna()

    print("\nScore Statistics:")
    print(valid_scores.describe())

    print("\nAssessment Type Distribution:")
    print(assessment["assessment_type"].value_counts())

    print("\nAverage Score by Assessment Type:")
    print(
        assessment.groupby("assessment_type")["score"]
        .mean()
        .round(2)
    )

    print("\nScore Availability:")
    print(assessment["score_status"].value_counts())


# --------------------------------------------------
# 4. ANALYSE ASSESSMENT WEIGHTS
# --------------------------------------------------

def analyse_assessment_weights(assessment):

    print("\n========== ASSESSMENT WEIGHT ANALYSIS ==========")

    weight_summary = (
        assessment.groupby("assessment_type")
        .agg(
            records=("id_assessment", "count"),
            average_weight=("weight", "mean"),
            total_weight=("weight", "sum")
        )
        .round(2)
    )

    print(weight_summary)


# --------------------------------------------------
# 5. ANALYSE LEARNING ENGAGEMENT
# --------------------------------------------------

def analyse_engagement(engagement):

    print("\n========== LEARNING ENGAGEMENT ANALYSIS ==========")

    print("\nTotal Learner Contexts:", len(engagement))

    print("\nClick Statistics:")

    print(engagement["total_clicks"].describe())

    print("\nInteraction Record Statistics:")

    print(engagement["interaction_records"].describe())


# --------------------------------------------------
# 6. ANALYSE ENGAGEMENT BY RESOURCE TYPE
# --------------------------------------------------

def analyse_resource_engagement():

    print("\n========== RESOURCE TYPE ENGAGEMENT ==========")

    resource_file = PROCESSED_PATH / "vle_activity_type_summary.csv"

    resource_data = pd.read_csv(resource_file)

    print("\nAvailable columns:")
    print(resource_data.columns.tolist())

    resource_summary = (
        resource_data.groupby("activity_type")
        .agg(
            learner_contexts=("id_student", "nunique"),
            total_clicks=("activity_clicks", "sum"),
            total_interactions=("activity_interactions", "sum"),
            average_clicks=("activity_clicks", "mean")
        )
        .sort_values("total_clicks", ascending=False)
        .round(2)
    )

    print("\nEngagement Summary by Resource Type:")
    print(resource_summary)

    output_file = PROCESSED_PATH / "resource_engagement_analysis.csv"

    resource_summary.to_csv(output_file)

    print("\nResource engagement analysis saved to:")
    print(output_file)

# --------------------------------------------------
# 7. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    assessment, engagement, profile = load_processed_data()

    analyse_assessment_performance(assessment)

    analyse_assessment_weights(assessment)

    analyse_engagement(engagement)

    analyse_resource_engagement()

    print("\nFeature exploration completed successfully.")