import pandas as pd
from pathlib import Path

from data_loader import load_core_datasets


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

PROCESSED_PATH.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 1. LOAD PROCESSED DATASETS
# ---------------------------------------------------------

def load_processed_datasets():

    print("=" * 65)
    print("UALIF - DATA HARMONIZATION ENGINE")
    print("=" * 65)

    datasets = load_core_datasets()

    return datasets


# ---------------------------------------------------------
# 2. CREATE UNIFIED LEARNER IDENTITY
# ---------------------------------------------------------

def create_unified_learner_identity(datasets):

    print("\n1. CREATING UNIFIED LEARNER IDENTITY")

    student_info = datasets["student_info"]

    # Each learner-course-presentation combination
    # represents a distinct learning context.

    learner_identity = student_info[
        [
            "id_student",
            "code_module",
            "code_presentation"
        ]
    ].drop_duplicates().copy()

    # Create a reproducible identifier for each
    # learner within a particular learning context.

    learner_identity["unified_learner_id"] = (
        learner_identity["id_student"].astype(str)
        + "_"
        + learner_identity["code_module"].astype(str)
        + "_"
        + learner_identity["code_presentation"].astype(str)
    )

    learner_identity = learner_identity[
        [
            "unified_learner_id",
            "id_student",
            "code_module",
            "code_presentation"
        ]
    ]

    print("Unique learner-context records:",
          len(learner_identity))

    print("Unique unified learner IDs:",
          learner_identity["unified_learner_id"].nunique())

    print("\nSample records:")
    print(learner_identity.head())

    learner_identity.to_csv(
        PROCESSED_PATH / "unified_learner_identity.csv",
        index=False
    )

    print("\nSaved: unified_learner_identity.csv")

    return learner_identity


# ---------------------------------------------------------
# 3. CREATE LEARNER PROFILE BASE
# ---------------------------------------------------------

def create_learner_profile_base(datasets, learner_identity):

    print("\n2. CREATING LEARNER PROFILE BASE")

    student_info = datasets["student_info"]

    # Join learner identity with demographic,
    # educational and academic outcome information.

    profile = learner_identity.merge(
        student_info,
        on=[
            "id_student",
            "code_module",
            "code_presentation"
        ],
        how="left",
        validate="one_to_one"
    )

    print("Learner profile records:", len(profile))

    print("Learner profile columns:", len(profile.columns))

    profile.to_csv(
        PROCESSED_PATH / "learner_profile_base.csv",
        index=False
    )

    print("\nSaved: learner_profile_base.csv")

    return profile
    
# ---------------------------------------------------------
# 4. INTEGRATE ASSESSMENT PERFORMANCE
# ---------------------------------------------------------

def integrate_assessment_performance(datasets, learner_identity):

    print("\n3. INTEGRATING ASSESSMENT PERFORMANCE")

    student_assessment = datasets["student_assessment"].copy()
    assessments = datasets["assessments"].copy()

    # Attach assessment metadata to learner submissions.

    assessment_data = student_assessment.merge(
        assessments[
            [
                "id_assessment",
                "code_module",
                "code_presentation",
                "assessment_type",
                "date",
                "weight"
            ]
        ],
        on="id_assessment",
        how="left",
        validate="many_to_one"
    )

    # Attach UALIF unified learner identity.

    assessment_data = assessment_data.merge(
        learner_identity,
        on=[
            "id_student",
            "code_module",
            "code_presentation"
        ],
        how="left",
        validate="many_to_one"
    )

    # Classify score availability without modifying scores.

    assessment_data["score_status"] = assessment_data[
        "score"
    ].apply(
        lambda value: "MISSING" if pd.isna(value) else "AVAILABLE"
    )

    # Preserve original scores, including genuine zero scores.

    assessment_data["score"] = pd.to_numeric(
        assessment_data["score"],
        errors="coerce"
    )

    # Save harmonized assessment evidence.

    output_file = (
        PROCESSED_PATH / "harmonized_assessment_performance.csv"
    )

    assessment_data.to_csv(output_file, index=False)

    print("Assessment records integrated:", len(assessment_data))

    print(
        "Unique learner contexts:",
        assessment_data["unified_learner_id"].nunique()
    )

    print("\nAssessment type distribution:")
    print(assessment_data["assessment_type"].value_counts())

    print("\nScore availability:")
    print(assessment_data["score_status"].value_counts())

    print("\nSaved:", output_file.name)

    return assessment_data

# ---------------------------------------------------------
# 5. GENERATE LEARNER PERFORMANCE SUMMARY
# ---------------------------------------------------------

def generate_learner_performance_summary(assessment_data):

    print("\n4. GENERATING LEARNER PERFORMANCE SUMMARY")

    # Aggregate assessment evidence by learner context.

    summary = assessment_data.groupby(
        "unified_learner_id"
    ).agg(
        total_assessments=("id_assessment", "count"),

        available_scores=("score", "count"),

        missing_scores=("score", lambda x: x.isna().sum()),

        average_score=("score", "mean"),

        highest_score=("score", "max"),

        lowest_score=("score", "min"),

        total_assessment_weight=("weight", "sum")
    ).reset_index()

    # Calculate assessment completion percentage.
    # This represents the proportion of assessment
    # records with an available score, not necessarily
    # formal submission completion.

    summary["score_availability_percentage"] = (
        summary["available_scores"]
        / summary["total_assessments"]
    ) * 100

    # Preserve contexts with no assessment records
    # when integrating the summary into the ULP.

    learner_profile = pd.read_csv(
        PROCESSED_PATH / "learner_profile_base.csv"
    )

    learner_profile = learner_profile.merge(
        summary,
        on="unified_learner_id",
        how="left",
        validate="one_to_one"
    )

    # Identify learner contexts without assessment evidence.

    learner_profile["assessment_evidence_status"] = (
        learner_profile["total_assessments"]
        .apply(
            lambda x: "NO_ASSESSMENT_RECORDS"
            if pd.isna(x)
            else "ASSESSMENT_RECORDS_AVAILABLE"
        )
    )

    output_file = (
        PROCESSED_PATH / "learner_performance_summary.csv"
    )

    learner_profile.to_csv(output_file, index=False)

    print("Total learner contexts:", len(learner_profile))

    print(
        "Contexts with assessment records:",
        learner_profile["total_assessments"].notna().sum()
    )

    print(
        "Contexts without assessment records:",
        learner_profile["total_assessments"].isna().sum()
    )

    print("\nAverage score across learner contexts:",
          round(summary["average_score"].mean(), 2))

    print("\nSaved:", output_file.name)

    return learner_profile
    
    
# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------

def main():

    datasets = load_processed_datasets()

    learner_identity = create_unified_learner_identity(datasets)

    learner_profile = create_learner_profile_base(
        datasets,
        learner_identity
    )
    
    assessment_data = integrate_assessment_performance(
    datasets,
    learner_identity
    )
    
    performance_summary = generate_learner_performance_summary(
    assessment_data)

    print("\n" + "=" * 65)
    print("DATA HARMONIZATION - STEP 1 COMPLETED")
    print("=" * 65)

    print("Unified learner identity records:",
          len(learner_identity))

    print("Learner profile records:",
          len(learner_profile))
          
    print("Assessment performance records:",
           len(assessment_data))
           
    print("Learner performance summary records:",
            len(performance_summary))

    print("\nOutput directory:")
    print(PROCESSED_PATH)


if __name__ == "__main__":
    main()
