import pandas as pd
from pathlib import Path

from data_loader import load_core_datasets


# ==============================================
# UALIF - DUPLICATE DETECTION MODULE
# ==============================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
)


def detect_exact_duplicates(datasets):

    """
    Detects records that are identical
    across all columns.
    """

    print("\n1. EXACT DUPLICATE ANALYSIS")

    results = []

    for name, df in datasets.items():

        duplicate_count = df.duplicated().sum()

        results.append({

            "Dataset": name,

            "Total_Records": len(df),

            "Exact_Duplicates": duplicate_count

        })

        print(
            f"{name}: {duplicate_count} exact duplicates"
        )

    return pd.DataFrame(results)


def detect_key_duplicates(datasets):

    """
    Detects repeated business identifiers.

    These records are flagged for investigation.
    They are not automatically deleted.
    """

    print("\n2. BUSINESS KEY DUPLICATE ANALYSIS")

    key_definitions = {

        "student_info": [
            "id_student",
            "code_module",
            "code_presentation"
        ],

        "student_assessment": [
            "id_student",
            "id_assessment"
        ],

        "assessments": [
            "id_assessment"
        ],

        "vle": [
            "id_site"
        ],

        "student_registration": [
            "id_student",
            "code_module",
            "code_presentation"
        ],

        "courses": [
            "code_module",
            "code_presentation"
        ]

    }

    results = []

    for name, keys in key_definitions.items():

        df = datasets[name]

        duplicate_mask = df.duplicated(
            subset=keys,
            keep=False
        )

        duplicate_count = duplicate_mask.sum()

        results.append({

            "Dataset": name,

            "Business_Key": ", ".join(keys),

            "Duplicate_Records": duplicate_count

        })

        print(
            f"{name}: {duplicate_count} records "
            f"with repeated business keys"
        )

    return pd.DataFrame(results)


def save_duplicate_reports(exact_report, key_report):

    """
    Saves duplicate investigation reports.
    """

    REPORT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    exact_report.to_csv(
        REPORT_PATH / "exact_duplicate_report.csv",
        index=False
    )

    key_report.to_csv(
        REPORT_PATH / "business_key_duplicate_report.csv",
        index=False
    )

    print("\nDuplicate reports saved successfully.")


# ==============================================
# MAIN EXECUTION
# ==============================================

if __name__ == "__main__":

    print("=" * 65)

    print("UALIF - DUPLICATE DETECTION MODULE")

    print("=" * 65)

    # Load complete datasets

    datasets = load_core_datasets()

    # Detect exact duplicates

    exact_report = detect_exact_duplicates(
        datasets
    )

    # Detect business key duplicates

    key_report = detect_key_duplicates(
        datasets
    )

    # Save reports

    save_duplicate_reports(
        exact_report,
        key_report
    )

    print("\n" + "=" * 65)

    print("DUPLICATE DETECTION COMPLETED")

    print("=" * 65)