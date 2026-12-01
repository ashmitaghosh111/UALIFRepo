import pandas as pd
from pathlib import Path

from data_loader import load_core_datasets


# ==============================================
# UALIF - MISSING VALUE HANDLER
# ==============================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"


def generate_missing_value_report(datasets):

    """
    Generates a missing-value report
    for all loaded datasets.
    """

    report = []

    for dataset_name, df in datasets.items():

        for column in df.columns:

            missing_count = df[column].isnull().sum()

            missing_percentage = (
                df[column].isnull().mean() * 100
            )

            report.append({

                "Dataset": dataset_name,

                "Attribute": column,

                "Missing_Count": missing_count,

                "Missing_Percentage": round(
                    missing_percentage, 2
                )

            })

    report_df = pd.DataFrame(report)

    return report_df


def handle_missing_values(datasets):

    """
    Handles missing information without
    introducing artificial values.
    """

    processed_datasets = {}

    for dataset_name, df in datasets.items():

        df = df.copy()

        # Preserve missing assessment information
        if dataset_name == "student_assessment":

            df["score_status"] = (
                df["score"]
                .notna()
                .map({
                    True: "VALID",
                    False: "MISSING"
                })
            )

        # Preserve missing demographic information
        if dataset_name == "student_info":

            df["imd_band_status"] = (
                df["imd_band"]
                .notna()
                .map({
                    True: "AVAILABLE",
                    False: "MISSING"
                })
            )

        processed_datasets[dataset_name] = df

    return processed_datasets


def save_processed_datasets(datasets):

    """
    Saves processed datasets separately.
    Original raw datasets remain unchanged.
    """

    PROCESSED_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    for dataset_name, df in datasets.items():

        output_file = (
            PROCESSED_PATH / f"{dataset_name}.csv"
        )

        df.to_csv(
            output_file,
            index=False
        )

        print(
            f"Saved: {output_file.name}"
        )


# ==============================================
# MAIN EXECUTION
# ==============================================

if __name__ == "__main__":

    print("=" * 65)

    print("UALIF - MISSING VALUE HANDLING MODULE")

    print("=" * 65)

    # Load original datasets

    datasets = load_core_datasets()

    # Generate missing value report

    print("\n1. GENERATING MISSING VALUE REPORT")

    missing_report = generate_missing_value_report(
        datasets
    )

    print(
        missing_report[
            missing_report["Missing_Count"] > 0
        ]
    )

    # Handle missing information

    print("\n2. APPLYING MISSING VALUE HANDLING")

    processed_datasets = handle_missing_values(
        datasets
    )

    # Display score status

    print("\n3. ASSESSMENT SCORE STATUS")

    print(
        processed_datasets[
            "student_assessment"
        ]["score_status"].value_counts()
    )

    # Display demographic status

    print("\n4. IMD BAND STATUS")

    print(
        processed_datasets[
            "student_info"
        ]["imd_band_status"].value_counts()
    )

    # Save processed datasets

    print("\n5. SAVING PROCESSED DATASETS")

    save_processed_datasets(
        processed_datasets
    )

    print("\n" + "=" * 65)

    print("MISSING VALUE HANDLING COMPLETED")

    print("=" * 65)