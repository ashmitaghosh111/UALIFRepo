import pandas as pd
from pathlib import Path


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

PROCESSED_PATH.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 1. LOAD HARMONIZED DATASETS
# ---------------------------------------------------------

def load_harmonized_datasets():

    print("=" * 65)
    print("UALIF - UNIFIED LEARNER PROFILE BUILDER")
    print("=" * 65)

    files = {
        "learner_profile": "learner_profile_base.csv",
        "performance": "learner_performance_summary.csv",
        "engagement": "harmonized_vle_engagement.csv"
    }

    datasets = {}

    for name, filename in files.items():

        filepath = PROCESSED_PATH / filename

        if not filepath.exists():
            raise FileNotFoundError(
                f"Required file not found: {filepath}"
            )

        datasets[name] = pd.read_csv(filepath)

        print(
            f"{name}: {len(datasets[name])} records loaded"
        )

    return datasets


# ---------------------------------------------------------
# 2. VALIDATE LEARNER IDENTITIES
# ---------------------------------------------------------

def validate_profile_keys(datasets):

    print("\n1. VALIDATING LEARNER PROFILE KEYS")

    profile = datasets["learner_profile"]

    performance = datasets["performance"]

    engagement = datasets["engagement"]

    key = "unified_learner_id"

    for name, dataframe in datasets.items():

        if key not in dataframe.columns:
            raise ValueError(
                f"{key} missing from {name}"
            )

        if dataframe[key].duplicated().any():
            raise ValueError(
                f"Duplicate learner identities found in {name}"
            )

    print("Learner profile keys: Valid")
    print("Performance keys: Valid")
    print("Engagement keys: Valid")

    return True


# ---------------------------------------------------------
# 3. INTEGRATE PERFORMANCE AND ENGAGEMENT
# ---------------------------------------------------------

def build_unified_learner_profile(datasets):

    print("\n2. INTEGRATING LEARNING DIMENSIONS")

    profile = datasets["learner_profile"].copy()

    performance_columns = [
        "unified_learner_id",
        "total_assessments",
        "available_scores",
        "missing_scores",
        "average_score",
        "highest_score",
        "lowest_score",
        "total_assessment_weight",
        "score_availability_percentage",
        "assessment_evidence_status"
    ]

    performance = datasets["performance"][
        performance_columns
    ].copy()

    engagement = datasets["engagement"][
        [
            "unified_learner_id",
            "total_clicks",
            "interaction_records",
            "zero_click_records"
        ]
    ].copy()

    # Integrate assessment performance.

    profile = profile.merge(
        performance,
        on="unified_learner_id",
        how="left",
        validate="one_to_one"
    )

    print(
        "Performance information integrated:",
        profile["total_assessments"].notna().sum()
    )

    # Integrate VLE engagement.

    profile = profile.merge(
        engagement,
        on="unified_learner_id",
        how="left",
        validate="one_to_one"
    )

    print(
        "Engagement information integrated:",
        profile["total_clicks"].notna().sum()
    )

    return profile


# ---------------------------------------------------------
# 4. CLASSIFY LEARNING EVIDENCE AVAILABILITY
# ---------------------------------------------------------

def classify_learning_evidence(profile):

    print("\n3. CLASSIFYING LEARNING EVIDENCE")

    # Assessment evidence status.

    profile["assessment_evidence_status"] = (
        profile["total_assessments"]
        .apply(
            lambda value:
            "NO_ASSESSMENT_RECORDS"
            if pd.isna(value)
            else "ASSESSMENT_RECORDS_AVAILABLE"
        )
    )

    # Engagement evidence status.

    profile["engagement_evidence_status"] = (
        profile["total_clicks"]
        .apply(
            lambda value:
            "NO_VLE_INTERACTION_RECORDS"
            if pd.isna(value)
            else "VLE_INTERACTION_AVAILABLE"
        )
    )

    # Overall evidence classification.

    def classify_evidence(row):

        assessment_available = (
            row["assessment_evidence_status"]
            == "ASSESSMENT_RECORDS_AVAILABLE"
        )

        engagement_available = (
            row["engagement_evidence_status"]
            == "VLE_INTERACTION_AVAILABLE"
        )

        if assessment_available and engagement_available:
            return "PERFORMANCE_AND_ENGAGEMENT_AVAILABLE"

        elif assessment_available:
            return "PERFORMANCE_ONLY"

        elif engagement_available:
            return "ENGAGEMENT_ONLY"

        return "NO_PERFORMANCE_OR_ENGAGEMENT_RECORDS"

    profile["learning_evidence_status"] = profile.apply(
        classify_evidence,
        axis=1
    )

    print("\nLearning evidence distribution:")

    print(
        profile["learning_evidence_status"].value_counts()
    )

    return profile


# ---------------------------------------------------------
# 5. GENERATE ULP QUALITY REPORT
# ---------------------------------------------------------

def generate_ulp_quality_report(profile):

    print("\n4. GENERATING ULP QUALITY REPORT")

    report = pd.DataFrame({

        "metric": [
            "Total learner contexts",
            "Contexts with assessment evidence",
            "Contexts without assessment evidence",
            "Contexts with VLE engagement",
            "Contexts without VLE engagement",
            "Contexts with average score available"
        ],

        "value": [

            len(profile),

            profile["total_assessments"].notna().sum(),

            profile["total_assessments"].isna().sum(),

            profile["total_clicks"].notna().sum(),

            profile["total_clicks"].isna().sum(),

            profile["average_score"].notna().sum()
        ]

    })

    report.to_csv(
        PROCESSED_PATH / "ulp_quality_report.csv",
        index=False
    )

    print(report.to_string(index=False))

    print("\nSaved: ulp_quality_report.csv")


# ---------------------------------------------------------
# 6. SAVE UNIFIED LEARNER PROFILE
# ---------------------------------------------------------

def save_unified_learner_profile(profile):

    print("\n5. SAVING UNIFIED LEARNER PROFILE")

    output_file = (
        PROCESSED_PATH / "unified_learner_profile.csv"
    )

    profile.to_csv(
        output_file,
        index=False
    )

    print("Saved:", output_file.name)

    print("Total learner contexts:", len(profile))

    print("Total profile attributes:", len(profile.columns))

    return output_file


# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------

def main():

    datasets = load_harmonized_datasets()

    validate_profile_keys(datasets)

    profile = build_unified_learner_profile(datasets)

    profile = classify_learning_evidence(profile)

    generate_ulp_quality_report(profile)

    save_unified_learner_profile(profile)

    print("\n" + "=" * 65)
    print("UALIF UNIFIED LEARNER PROFILE CREATED")
    print("=" * 65)

    print(
        "Final learner profile records:",
        len(profile)
    )

    print(
        "Final learner profile attributes:",
        len(profile.columns)
    )

    print("\nOutput directory:")
    print(PROCESSED_PATH)


if __name__ == "__main__":
    main()