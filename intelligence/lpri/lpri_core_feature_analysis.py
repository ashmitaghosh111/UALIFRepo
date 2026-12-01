import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH / "lpri_evidence_eligibility.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lpri_core_feature_analysis.csv"
)


def analyze_core_features():

    df = pd.read_csv(INPUT_FILE)

    features = [
        "net_progression_change",
        "improvement_percentage"
    ]

    # Keep learners with sufficient evidence
    analysis_df = df.dropna(
        subset=features
    ).copy()

    print("\nCORE FEATURE ANALYSIS")

    print(
        "Learner contexts with both features:",
        len(analysis_df)
    )

    print("\nFEATURE DISTRIBUTIONS")

    print(
        analysis_df[features]
        .describe()
        .round(3)
    )

    # Correlation
    print("\nSPEARMAN CORRELATION")

    print(
        analysis_df[features]
        .corr(method="spearman")
        .round(3)
    )

    # Direction and improvement agreement
    analysis_df["progression_direction"] = np.select(
        [
            analysis_df["net_progression_change"] > 0,
            analysis_df["net_progression_change"] < 0
        ],
        [
            "POSITIVE",
            "NEGATIVE"
        ],
        default="UNCHANGED"
    )

    analysis_df["improvement_pattern"] = np.select(
        [
            analysis_df["improvement_percentage"] > 50,
            analysis_df["improvement_percentage"] < 50
        ],
        [
            "MORE_IMPROVEMENTS",
            "MORE_DECLINES"
        ],
        default="EQUAL"
    )

    comparison = pd.crosstab(
        analysis_df["progression_direction"],
        analysis_df["improvement_pattern"]
    )

    print("\nPROGRESSION DIRECTION VS IMPROVEMENT PATTERN")

    print(comparison)

    # Save detailed analysis
    analysis_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nAnalysis saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    analyze_core_features()

    print("\nCore feature analysis completed.")