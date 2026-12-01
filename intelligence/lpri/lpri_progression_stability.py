import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "lpri_assessment_progression.csv"
OUTPUT_FILE = PROCESSED_PATH / "lpri_progression_stability.csv"


def load_data():

    df = pd.read_csv(INPUT_FILE)

    df["percentile_change"] = pd.to_numeric(
        df["percentile_change"], errors="coerce"
    )

    df = df.dropna(
        subset=["unified_learner_id", "percentile_change"]
    ).copy()

    print("Valid consecutive assessment changes:", len(df))

    return df


def calculate_stability(df):

    print("\nCalculating progression stability...")

    summary = (
        df.groupby("unified_learner_id")
        .agg(
            transition_count=("percentile_change", "count"),
            average_absolute_change=(
                "percentile_change",
                lambda x: x.abs().mean()
            ),
            change_std=("percentile_change", "std"),
            average_change=("percentile_change", "mean"),
            improvement_count=(
                "percentile_change",
                lambda x: (x > 0).sum()
            ),
            decline_count=(
                "percentile_change",
                lambda x: (x < 0).sum()
            ),
            unchanged_count=(
                "percentile_change",
                lambda x: (x == 0).sum()
            )
        )
        .reset_index()
    )

    summary["improvement_percentage"] = (
        summary["improvement_count"]
        / summary["transition_count"] * 100
    )

    summary["decline_percentage"] = (
        summary["decline_count"]
        / summary["transition_count"] * 100
    )

    summary["stability_evidence_status"] = summary[
        "transition_count"
    ].apply(
        lambda x: "SUFFICIENT_FOR_EXPLORATORY_ANALYSIS"
        if x >= 2 else "LIMITED_EVIDENCE"
    )

    return summary


def analyse_results(summary):

    print("\n========== PROGRESSION STABILITY ANALYSIS ==========")

    print("\nLearner contexts analysed:")
    print(len(summary))

    print("\nAverage absolute percentile change:")
    print(summary["average_absolute_change"].describe().round(2))

    print("\nStandard deviation of changes:")
    print(summary["change_std"].describe().round(2))

    print("\nImprovement percentage:")
    print(summary["improvement_percentage"].describe().round(2))

    print("\nDecline percentage:")
    print(summary["decline_percentage"].describe().round(2))

    print("\nEvidence availability:")
    print(summary["stability_evidence_status"].value_counts())


def save_results(summary):

    summary.to_csv(OUTPUT_FILE, index=False)

    print("\nProgression stability report saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    data = load_data()

    stability_summary = calculate_stability(data)

    analyse_results(stability_summary)

    save_results(stability_summary)

    print("\nProgression stability analysis completed successfully.")
