import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH / "lpri_evidence_eligibility.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lpri_progression_disagreement.csv"
)


def analyze_disagreement():

    df = pd.read_csv(INPUT_FILE)

    df = df.dropna(
        subset=[
            "net_progression_change",
            "improvement_percentage",
            "average_absolute_change"
        ]
    ).copy()

    df["progression_direction"] = np.select(
        [
            df["net_progression_change"] > 0,
            df["net_progression_change"] < 0
        ],
        [
            "POSITIVE",
            "NEGATIVE"
        ],
        default="UNCHANGED"
    )

    df["improvement_pattern"] = np.select(
        [
            df["improvement_percentage"] > 50,
            df["improvement_percentage"] < 50
        ],
        [
            "MORE_IMPROVEMENTS",
            "MORE_DECLINES"
        ],
        default="EQUAL"
    )

    # Identify contradictory patterns
    df["progression_pattern"] = "ALIGNED"

    df.loc[
        (
            (df["progression_direction"] == "NEGATIVE") &
            (df["improvement_pattern"] == "MORE_IMPROVEMENTS")
        ) |
        (
            (df["progression_direction"] == "POSITIVE") &
            (df["improvement_pattern"] == "MORE_DECLINES")
        ),
        "progression_pattern"
    ] = "CONTRADICTORY"

    print("\nPROGRESSION PATTERN DISTRIBUTION")

    print(
        df["progression_pattern"].value_counts()
    )

    print("\nCOMPARISON OF ALIGNED AND CONTRADICTORY PATTERNS")

    comparison = df.groupby(
        "progression_pattern"
    ).agg(
        learner_contexts=("net_progression_change", "count"),
        average_net_progression=("net_progression_change", "mean"),
        average_improvement_percentage=("improvement_percentage", "mean"),
        average_absolute_change=("average_absolute_change", "mean")
    )

    print(comparison.round(3))

    print("\nCONTRADICTORY PATTERN BREAKDOWN")

    contradictory = df[
        df["progression_pattern"] == "CONTRADICTORY"
    ]

    print(
        pd.crosstab(
            contradictory["progression_direction"],
            contradictory["improvement_pattern"]
        )
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nDetailed results saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    analyze_disagreement()

    print("\nProgression disagreement analysis completed.")