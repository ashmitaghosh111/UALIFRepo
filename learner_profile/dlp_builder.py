
import pandas as pd
from pathlib import Path


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

PROCESSED_PATH.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 1. LOAD REQUIRED DATASETS
# ---------------------------------------------------------

def load_dlp_datasets():

    print("=" * 65)
    print("UALIF - DIGITAL LEARNING PASSPORT BUILDER")
    print("=" * 65)

    files = {
        "learner_profile": "unified_learner_profile.csv",
        "assessment": "harmonized_assessment_performance.csv",
        "engagement": "harmonized_vle_engagement.csv",
        "registration": "student_registration.csv"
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
# 2. CREATE COURSE LEARNING HISTORY
# ---------------------------------------------------------

def create_learning_history(datasets):

    print("\n1. CREATING COURSE LEARNING HISTORY")

    profile = datasets["learner_profile"]

    registration = datasets["registration"]

    history = profile[
        [
            "unified_learner_id",
            "id_student",
            "code_module",
            "code_presentation",
            "highest_education",
            "num_of_prev_attempts",
            "studied_credits",
            "final_result"
        ]
    ].merge(
        registration[
            [
                "id_student",
                "code_module",
                "code_presentation",
                "date_registration",
                "date_unregistration"
            ]
        ],
        on=[
            "id_student",
            "code_module",
            "code_presentation"
        ],
        how="left",
        validate="one_to_one"
    )

    history["learning_record_type"] = "COURSE_ENROLMENT"

    print("Course learning history records:", len(history))

    return history


# ---------------------------------------------------------
# 3. CREATE ASSESSMENT ACHIEVEMENT HISTORY
# ---------------------------------------------------------

def create_assessment_history(datasets):

    print("\n2. CREATING ASSESSMENT ACHIEVEMENT HISTORY")

    assessment = datasets["assessment"].copy()

    assessment["achievement_status"] = assessment[
        "score"
    ].apply(
        lambda value:
        "SCORE_AVAILABLE"
        if pd.notna(value)
        else "SCORE_MISSING"
    )

    assessment["learning_record_type"] = "ASSESSMENT"

    assessment_history = assessment[
        [
            "unified_learner_id",
            "id_assessment",
            "assessment_type",
            "date",
            "weight",
            "score",
            "score_status",
            "achievement_status",
            "learning_record_type"
        ]
    ].copy()

    assessment_history = assessment_history.sort_values(
        ["unified_learner_id", "date", "id_assessment"],
        na_position="last"
    )

    # Calculate score change between consecutive
    # assessments within the same learner context.

    assessment_history["previous_score"] = (
        assessment_history.groupby(
            "unified_learner_id"
        )["score"].shift(1)
    )

    assessment_history["score_change"] = (
        assessment_history["score"]
        - assessment_history["previous_score"]
    )

    def classify_progress(row):

        if pd.isna(row["score_change"]):
            return "BASELINE"

        if row["score_change"] > 0:
            return "IMPROVED"

        if row["score_change"] < 0:
            return "DECLINED"

        return "UNCHANGED"

    assessment_history["assessment_progress"] = (
        assessment_history.apply(
            classify_progress,
            axis=1
        )
    )

    print("Assessment history records:", len(assessment_history))

    return assessment_history


# ---------------------------------------------------------
# 4. CREATE ENGAGEMENT HISTORY
# ---------------------------------------------------------

def create_engagement_history(datasets):

    print("\n3. CREATING ENGAGEMENT HISTORY")

    engagement = datasets["engagement"].copy()

    engagement["learning_record_type"] = "VLE_ENGAGEMENT"

    engagement["engagement_evidence_status"] = (
        "INTERACTION_RECORDED"
    )

    print("Engagement history records:", len(engagement))

    return engagement


# ---------------------------------------------------------
# 5. CREATE DIGITAL LEARNING PASSPORT SUMMARY
# ---------------------------------------------------------

def create_dlp_summary(
    learning_history,
    assessment_history,
    engagement_history
):

    print("\n4. GENERATING DIGITAL LEARNING PASSPORT SUMMARY")

    course_summary = learning_history[
        [
            "unified_learner_id",
            "code_module",
            "code_presentation",
            "final_result",
            "learning_record_type"
        ]
    ].copy()

    course_summary = course_summary.rename(
        columns={
            "final_result": "academic_outcome"
        }
    )

    assessment_summary = assessment_history.groupby(
        "unified_learner_id"
    ).agg(
        assessment_records=("id_assessment", "count"),
        available_scores=("score", "count"),
        average_assessment_score=("score", "mean")
    ).reset_index()

    engagement_summary = engagement_history[
        [
            "unified_learner_id",
            "total_clicks",
            "interaction_records"
        ]
    ].copy()

    passport = course_summary.merge(
        assessment_summary,
        on="unified_learner_id",
        how="left",
        validate="one_to_one"
    )

    passport = passport.merge(
        engagement_summary,
        on="unified_learner_id",
        how="left",
        validate="one_to_one"
    )

    passport["assessment_evidence_status"] = (
        passport["assessment_records"]
        .apply(
            lambda value:
            "AVAILABLE"
            if pd.notna(value)
            else "NOT_AVAILABLE"
        )
    )

    passport["engagement_evidence_status"] = (
        passport["total_clicks"]
        .apply(
            lambda value:
            "AVAILABLE"
            if pd.notna(value)
            else "NOT_AVAILABLE"
        )
    )

    print("Digital Learning Passport records:", len(passport))

    return passport


# ---------------------------------------------------------
# 6. SAVE DLP OUTPUTS
# ---------------------------------------------------------

def save_dlp_outputs(
    learning_history,
    assessment_history,
    engagement_history,
    passport
):

    print("\n5. SAVING DIGITAL LEARNING PASSPORT OUTPUTS")

    outputs = {
        "dlp_course_learning_history.csv": learning_history,
        "dlp_assessment_history.csv": assessment_history,
        "dlp_engagement_history.csv": engagement_history,
        "digital_learning_passport.csv": passport
    }

    for filename, dataframe in outputs.items():

        dataframe.to_csv(
            PROCESSED_PATH / filename,
            index=False
        )

        print(
            f"Saved: {filename} "
            f"({len(dataframe)} records)"
        )


# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------

def main():

    datasets = load_dlp_datasets()

    learning_history = create_learning_history(datasets)

    assessment_history = create_assessment_history(datasets)

    engagement_history = create_engagement_history(datasets)

    passport = create_dlp_summary(
        learning_history,
        assessment_history,
        engagement_history
    )

    save_dlp_outputs(
        learning_history,
        assessment_history,
        engagement_history,
        passport
    )

    print("\n" + "=" * 65)
    print("UALIF DIGITAL LEARNING PASSPORT CREATED")
    print("=" * 65)

    print("Course history records:", len(learning_history))
    print("Assessment history records:", len(assessment_history))
    print("Engagement history records:", len(engagement_history))
    print("Passport records:", len(passport))

    print("\nOutput directory:")
    print(PROCESSED_PATH)


if __name__ == "__main__":
    main()
