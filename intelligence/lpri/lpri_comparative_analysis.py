import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

PROGRESSION_FILE = PROCESSED_PATH / "lpri_progression_analysis.csv"
TREND_FILE = PROCESSED_PATH / "lpri_trend_analysis.csv"
STABILITY_FILE = PROCESSED_PATH / "lpri_progression_stability.csv"

OUTPUT_FILE = PROCESSED_PATH / "lpri_comparative_analysis.csv"


def load_data():

    progression = pd.read_csv(PROGRESSION_FILE)
    trend = pd.read_csv(TREND_FILE)
    stability = pd.read_csv(STABILITY_FILE)

    print("Progression records:", len(progression))
    print("Trend records:", len(trend))
    print("Stability records:", len(stability))

    return progression, trend, stability


def combine_analysis(progression, trend, stability):

    print("\nCombining progression dimensions...")

    # Retain all learner contexts in the overall progression dataset.
    combined = progression.merge(
        trend[
            [
                "unified_learner_id",
                "progression_slope",
                "correlation",
                "trend_p_value",
                "trend_status"
            ]
        ],
        on="unified_learner_id",
        how="left",
        validate="one_to_one"
    )

    combined = combined.merge(
        stability[
            [
                "unified_learner_id",
                "transition_count",
                "average_absolute_change",
                "change_std",
                "average_change",
                "improvement_percentage",
                "decline_percentage",
                "stability_evidence_status"
            ]
        ],
        on="unified_learner_id",
        how="left",
        validate="one_to_one"
    )

    return combined


def analyse_results(df):

    print("\n========== COMPARATIVE LPrI ANALYSIS ==========")

    print("\nTotal learner contexts:")
    print(len(df))

    print("\nAvailable trend evidence:")
    print(df["trend_status"].value_counts(dropna=False))

    print("\nAverage progression dimensions:")

    columns = [
        "overall_progression_change",
        "progression_slope",
        "average_absolute_change",
        "change_std",
        "improvement_percentage",
        "decline_percentage"
    ]

    print(df[columns].describe().round(2))

    print("\nCorrelation between progression dimensions:")

    print(
        df[columns].corr(method="spearman").round(3)
    )

    print("\nMissing evidence by dimension:")

    print(df[columns].isna().sum())


def save_results(df):

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nComparative analysis saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    progression, trend, stability = load_data()

    combined = combine_analysis(
        progression,
        trend,
        stability
    )

    analyse_results(combined)

    save_results(combined)

    print("\nLPrI comparative analysis completed successfully.")