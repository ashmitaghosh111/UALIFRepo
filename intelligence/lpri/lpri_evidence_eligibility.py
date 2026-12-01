import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

PROGRESSION_FILE = (
    PROCESSED_PATH / "lpri_date_level_summary.csv"
)

TREND_FILE = (
    PROCESSED_PATH / "lpri_date_trend_analysis.csv"
)

VOLATILITY_FILE = (
    PROCESSED_PATH / "lpri_date_volatility_analysis.csv"
)


def analyse_eligibility():

    progression = pd.read_csv(PROGRESSION_FILE)
    trend = pd.read_csv(TREND_FILE)
    volatility = pd.read_csv(VOLATILITY_FILE)

    df = progression.merge(
        trend[
            [
                "unified_learner_id",
                "progression_slope_per_day",
                "trend_status",
                "r_squared"
            ]
        ],
        on="unified_learner_id",
        how="left"
    )

    df = df.merge(
        volatility[
            [
                "unified_learner_id",
                "transition_count",
                "improvement_percentage",
                "average_absolute_change",
                "progression_change_std"
            ]
        ],
        on="unified_learner_id",
        how="left",
        suffixes=("", "_volatility")
    )

    # Evidence-based availability indicators
    df["direction_available"] = (
        df["distinct_dates"] >= 2
    )

    df["trend_available"] = (
        df["distinct_dates"] >= 3
    )

    df["improvement_frequency_available"] = (
        df["transition_count"] >= 1
    )

    df["volatility_available"] = (
        df["transition_count"] >= 2
    )

    print("Total learner contexts:", len(df))

    print("\nIndicator availability:")

    availability = pd.DataFrame({
        "indicator": [
            "Progression direction",
            "Progression trend",
            "Improvement frequency",
            "Progression volatility"
        ],
        "available_contexts": [
            df["direction_available"].sum(),
            df["trend_available"].sum(),
            df["improvement_frequency_available"].sum(),
            df["volatility_available"].sum()
        ]
    })

    availability["availability_percentage"] = (
        availability["available_contexts"]
        / len(df) * 100
    )

    print(availability.round(2).to_string(index=False))

    # Identify contexts with all three proposed core indicators
    df["core_progression_evidence"] = (
        df["direction_available"]
        & df["trend_available"]
        & df["improvement_frequency_available"]
    )

    print("\nContexts with all three core indicators:")
    print(df["core_progression_evidence"].sum())

    print("\nContexts without sufficient core evidence:")
    print((~df["core_progression_evidence"]).sum())

    print("\nEvidence categories:")

    print(
        df["distinct_dates"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    output_file = (
        PROCESSED_PATH / "lpri_evidence_eligibility.csv"
    )

    df.to_csv(output_file, index=False)

    print("\nEligibility report saved:")
    print(output_file)


if __name__ == "__main__":

    analyse_eligibility()

    print("\nLPrI evidence eligibility analysis completed.")