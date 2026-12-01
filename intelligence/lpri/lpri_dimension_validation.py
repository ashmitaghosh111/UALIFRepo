import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "lpri_comparative_analysis.csv"

OUTPUT_FILE = PROCESSED_PATH / "lpri_dimension_validation.csv"


def load_data():

    df = pd.read_csv(INPUT_FILE)

    print("Total learner contexts:", len(df))

    return df


def validate_dimensions(df):

    print("\n========== LPrI DIMENSION VALIDATION ==========")

    dimensions = [
        "overall_progression_change",
        "progression_slope",
        "improvement_percentage",
        "average_absolute_change",
        "change_std"
    ]

    available = df[dimensions].copy()

    print("\nAvailable observations per dimension:")
    print(available.count())

    print("\nSpearman correlation:")
    print(available.corr(method="spearman").round(3))

    print("\nPearson correlation:")
    print(available.corr(method="pearson").round(3))

    print("\nProgression trend versus improvement consistency:")

    print(
        pd.crosstab(
            df["trend_status"],
            pd.cut(
                df["improvement_percentage"],
                bins=[-1, 33.33, 66.67, 101],
                labels=["LOW_IMPROVEMENT", "MODERATE_IMPROVEMENT", "HIGH_IMPROVEMENT"]
            ),
            dropna=False
        )
    )

    print("\nEvidence availability:")

    print(
        df[
            [
                "overall_progression_change",
                "progression_slope",
                "improvement_percentage"
            ]
        ].notna().sum()
    )

    return available


def save_results(df):

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nDimension validation data saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    data = load_data()

    dimensions = validate_dimensions(data)

    save_results(data)

    print("\nLPrI dimension validation completed successfully.")
