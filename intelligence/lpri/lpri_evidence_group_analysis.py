import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH / "lpri_evidence_eligibility.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lpri_evidence_group_analysis.csv"
)


def analyze_evidence_groups():

    df = pd.read_csv(INPUT_FILE)

    # Create evidence groups using distinct assessment dates
    df["evidence_group"] = pd.cut(
        df["distinct_dates"],
        bins=[0, 2, 5, 8, float("inf")],
        labels=[
            "LOW_EVIDENCE_1_TO_2_DATES",
            "MODERATE_EVIDENCE_3_TO_5_DATES",
            "GOOD_EVIDENCE_6_TO_8_DATES",
            "HIGH_EVIDENCE_ABOVE_8_DATES"
        ]
    )

    print("\nLEARNER DISTRIBUTION BY EVIDENCE GROUP")

    print(
        df["evidence_group"]
        .value_counts()
        .sort_index()
    )

    print("\nPROGRESSION METRICS BY EVIDENCE GROUP")

    summary = df.groupby(
        "evidence_group",
        observed=False
    ).agg(
        learner_contexts=("unified_learner_id", "count"),
        average_dates=("distinct_dates", "mean"),
        average_net_progression=(
            "net_progression_change", "mean"
        ),
        median_net_progression=(
            "net_progression_change", "median"
        ),
        average_improvement_percentage=(
            "improvement_percentage", "mean"
        ),
        average_progression_slope=(
            "progression_slope_per_day", "mean"
        ),
        average_absolute_change=(
            "average_absolute_change", "mean"
        )
    )

    print(summary.round(3))

    summary.to_csv(OUTPUT_FILE)

    print("\nEvidence group analysis saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    analyze_evidence_groups()

    print("\nLPrI evidence group analysis completed.")