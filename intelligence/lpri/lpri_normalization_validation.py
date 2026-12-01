import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH / "lpri_evidence_eligibility.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lpri_normalization_validation.csv"
)


def validate_normalization_features():

    df = pd.read_csv(INPUT_FILE)

    features = [
        "net_progression_change",
        "improvement_percentage",
        "progression_slope_per_day",
        "average_absolute_change"
    ]

    print("\nFEATURE AVAILABILITY")

    for feature in features:

        available = df[feature].notna().sum()

        missing = df[feature].isna().sum()

        print(
            f"{feature}: "
            f"Available = {available}, "
            f"Missing = {missing}"
        )

    print("\nSPEARMAN CORRELATION")

    spearman = df[features].corr(
        method="spearman"
    )

    print(spearman.round(3))

    print("\nPEARSON CORRELATION")

    pearson = df[features].corr(
        method="pearson"
    )

    print(pearson.round(3))

    spearman.to_csv(
        OUTPUT_FILE
    )

    print("\nValidation saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    validate_normalization_features()

    print("\nLPrI normalization validation completed.")