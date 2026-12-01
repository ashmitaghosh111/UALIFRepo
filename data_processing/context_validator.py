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
# LOAD DATASETS
# ---------------------------------------------------------

def load_data():
    print("=" * 65)
    print("UALIF - CONTEXT-AWARE DATA VALIDATION ENGINE")
    print("=" * 65)

    datasets = load_core_datasets()

    return datasets


# ---------------------------------------------------------
# 1. COURSE AND PRESENTATION VALIDATION
# ---------------------------------------------------------

def validate_learner_course_relationship(datasets):

    print("\n1. LEARNER COURSE-PRESENTATION VALIDATION")

    student_info = datasets["student_info"]
    registration = datasets["student_registration"]

    # Valid learner-course-presentation combinations
    valid_combinations = student_info[
        ["id_student", "code_module", "code_presentation"]
    ].drop_duplicates()

    registration_combinations = registration[
        ["id_student", "code_module", "code_presentation"]
    ].drop_duplicates()

    merged = registration_combinations.merge(
        valid_combinations,
        on=["id_student", "code_module", "code_presentation"],
        how="left",
        indicator=True
    )

    invalid = merged[merged["_merge"] == "left_only"].drop(
        columns=["_merge"]
    )

    print("Invalid registration combinations:", len(invalid))

    invalid.to_csv(
        PROCESSED_PATH / "invalid_learner_course_relationships.csv",
        index=False
    )

    return invalid


# ---------------------------------------------------------
# 2. ASSESSMENT COURSE-PRESENTATION VALIDATION
# ---------------------------------------------------------

def validate_assessment_context(datasets):

    print("\n2. ASSESSMENT COURSE-PRESENTATION VALIDATION")

    assessments = datasets["assessments"]
    student_assessment = datasets["student_assessment"]
    student_info = datasets["student_info"]

    # Attach course and presentation information
    # to every learner assessment submission.

    submission_context = student_assessment.merge(
        assessments[
            ["id_assessment", "code_module", "code_presentation"]
        ],
        on="id_assessment",
        how="left",
        validate="many_to_one"
    )

    # Build the valid learner-course-presentation combinations.

    learner_context = student_info[
        ["id_student", "code_module", "code_presentation"]
    ].drop_duplicates()

    # Validate using all three fields instead of
    # matching only on id_student.

    checked = submission_context.merge(
        learner_context,
        on=[
            "id_student",
            "code_module",
            "code_presentation"
        ],
        how="left",
        indicator=True,
        validate="many_to_one"
    )

    # Records without a matching learner-course-presentation
    # combination are considered invalid.

    invalid = checked[
        checked["_merge"] == "left_only"
    ].drop(columns=["_merge"])

    print(
        "Assessment submissions with mismatched "
        "course context:",
        len(invalid)
    )

    invalid.to_csv(
        PROCESSED_PATH / "invalid_assessment_context.csv",
        index=False
    )

    return invalid

    print("\n2. ASSESSMENT COURSE-PRESENTATION VALIDATION")

    assessments = datasets["assessments"]
    student_assessment = datasets["student_assessment"]
    student_info = datasets["student_info"]

    # Attach assessment context to learner submissions
    submission_context = student_assessment.merge(
        assessments[
            ["id_assessment", "code_module", "code_presentation"]
        ],
        on="id_assessment",
        how="left",
        suffixes=("_submission", "_assessment")
    )

    # Match each submission against the learner's course
    learner_context = student_info[
        ["id_student", "code_module", "code_presentation"]
    ].drop_duplicates()

    checked = submission_context.merge(
        learner_context,
        on="id_student",
        how="left",
        suffixes=("_assessment", "_learner")
    )

    invalid = checked[
        (checked["code_module_assessment"] != checked["code_module_learner"])
        |
        (
            checked["code_presentation_assessment"]
            != checked["code_presentation_learner"]
        )
    ]

    print("Assessment submissions with mismatched course context:",
          len(invalid))

    invalid.to_csv(
        PROCESSED_PATH / "invalid_assessment_context.csv",
        index=False
    )

    return invalid


# ---------------------------------------------------------
# 3. ASSESSMENT DATE VALIDATION
# ---------------------------------------------------------

def validate_assessment_dates(datasets):

    print("\n3. ASSESSMENT DATE VALIDATION")

    assessments = datasets["assessments"]

    # Convert dates to numeric values where possible
    assessment_dates = pd.to_numeric(
        assessments["date"],
        errors="coerce"
    )

    # OULAD assessment dates are expressed as days
    # relative to the beginning of the presentation.
    invalid = assessments[
        assessment_dates.notna() & (assessment_dates < 0)
    ].copy()

    print("Assessment records with negative dates:", len(invalid))

    invalid.to_csv(
        PROCESSED_PATH / "invalid_assessment_dates.csv",
        index=False
    )

    missing_dates = assessments["date"].isna().sum()

    print("Assessment records with missing dates:", missing_dates)

    return invalid


# ---------------------------------------------------------
# 4. REGISTRATION DATE VALIDATION
# ---------------------------------------------------------

def validate_registration_dates(datasets):

    print("\n4. REGISTRATION DATE VALIDATION")

    registration = datasets["student_registration"].copy()

    registration["date_registration"] = pd.to_numeric(
        registration["date_registration"],
        errors="coerce"
    )

    registration["date_unregistration"] = pd.to_numeric(
        registration["date_unregistration"],
        errors="coerce"
    )

    # A recorded unregistration date should not precede
    # the recorded registration date.
    invalid = registration[
        registration["date_unregistration"].notna()
        &
        registration["date_registration"].notna()
        &
        (
            registration["date_unregistration"]
            < registration["date_registration"]
        )
    ].copy()

    print("Invalid registration date sequences:", len(invalid))

    invalid.to_csv(
        PROCESSED_PATH / "invalid_registration_dates.csv",
        index=False
    )

    return invalid


# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------

def main():

    datasets = load_data()

    learner_errors = validate_learner_course_relationship(datasets)

    assessment_errors = validate_assessment_context(datasets)

    assessment_date_errors = validate_assessment_dates(datasets)

    registration_date_errors = validate_registration_dates(datasets)

    print("\n" + "=" * 65)
    print("CONTEXT-AWARE VALIDATION SUMMARY")
    print("=" * 65)

    print("Learner-course errors:", len(learner_errors))
    print("Assessment-context errors:", len(assessment_errors))
    print("Assessment-date errors:", len(assessment_date_errors))
    print("Registration-date errors:", len(registration_date_errors))

    print("\nValidation reports saved in:")
    print(PROCESSED_PATH)

    print("\nCONTEXT-AWARE VALIDATION COMPLETED")


if __name__ == "__main__":
    main()
