import pandas as pd
from pathlib import Path

from data_loader import load_core_datasets


# ==============================================
# UALIF - DATA VALIDATION ENGINE
# ==============================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_PATH = PROJECT_ROOT / "dataset" / "processed"


def validate_identifiers(datasets):

    print("\n1. IDENTIFIER VALIDATION")

    results = []

    checks = {

        "student_info": ["id_student"],

        "student_assessment": [
            "id_student",
            "id_assessment"
        ],

        "assessments": ["id_assessment"],

        "student_registration": ["id_student"],

        "vle": ["id_site"]

    }

    for name, columns in checks.items():

        df = datasets[name]

        for column in columns:

            invalid_count = df[column].isnull().sum()

            results.append({

                "Dataset": name,

                "Attribute": column,

                "Invalid_Records": invalid_count

            })

            print(
                f"{name}.{column}: {invalid_count} invalid records"
            )

    return pd.DataFrame(results)


def validate_assessment_scores(datasets):

    print("\n2. ASSESSMENT SCORE VALIDATION")

    df = datasets["student_assessment"]

    invalid_scores = df[
        df["score"].notna() &
        (
            (df["score"] < 0) |
            (df["score"] > 100)
        )
    ]

    print("Scores outside 0-100:", len(invalid_scores))

    return invalid_scores


def validate_assessment_relationships(datasets):

    print("\n3. ASSESSMENT REFERENTIAL INTEGRITY")

    student_assessment = datasets["student_assessment"]

    assessments = datasets["assessments"]

    valid_assessment_ids = set(
        assessments["id_assessment"]
    )

    invalid_records = student_assessment[
        ~student_assessment["id_assessment"].isin(
            valid_assessment_ids
        )
    ]

    print(
        "Assessment records with unknown IDs:",
        len(invalid_records)
    )

    return invalid_records


def validate_student_relationships(datasets):

    print("\n4. LEARNER REFERENTIAL INTEGRITY")

    student_info = datasets["student_info"]

    student_assessment = datasets["student_assessment"]

    valid_student_ids = set(
        student_info["id_student"]
    )

    invalid_records = student_assessment[
        ~student_assessment["id_student"].isin(
            valid_student_ids
        )
    ]

    print(
        "Assessment records with unknown learners:",
        len(invalid_records)
    )

    return invalid_records


def validate_categorical_values(datasets):

    print("\n5. CATEGORICAL VALUE VALIDATION")

    df = datasets["student_info"]

    valid_gender = ["M", "F"]

    valid_results = [
        "Pass",
        "Fail",
        "Distinction",
        "Withdrawn"
    ]

    invalid_gender = df[
        ~df["gender"].isin(valid_gender)
    ]

    invalid_results = df[
        ~df["final_result"].isin(valid_results)
    ]

    print("Invalid gender values:", len(invalid_gender))

    print("Invalid final result values:", len(invalid_results))

    return invalid_gender, invalid_results


def save_validation_reports(reports):

    REPORT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    for filename, df in reports.items():

        df.to_csv(
            REPORT_PATH / filename,
            index=False
        )

        print(f"Saved: {filename}")


# ==============================================
# MAIN EXECUTION
# ==============================================

if __name__ == "__main__":

    print("=" * 65)

    print("UALIF - DATA VALIDATION ENGINE")

    print("=" * 65)

    datasets = load_core_datasets()

    identifier_report = validate_identifiers(datasets)

    invalid_scores = validate_assessment_scores(datasets)

    invalid_assessments = validate_assessment_relationships(
        datasets
    )

    invalid_students = validate_student_relationships(
        datasets
    )

    invalid_gender, invalid_results = validate_categorical_values(
        datasets
    )

    reports = {

        "identifier_validation.csv": identifier_report,

        "invalid_assessment_scores.csv": invalid_scores,

        "invalid_assessment_references.csv": invalid_assessments,

        "invalid_student_references.csv": invalid_students,

        "invalid_gender_values.csv": invalid_gender,

        "invalid_final_results.csv": invalid_results

    }

    print("\n6. SAVING VALIDATION REPORTS")

    save_validation_reports(reports)

    print("\n" + "=" * 65)

    print("DATA VALIDATION COMPLETED")

    print("=" * 65)