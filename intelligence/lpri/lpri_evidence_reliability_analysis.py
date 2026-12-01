import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH / "lpri_evidence_eligibility.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lpri_evidence_reliability_analysis.csv"
)


def analyze_evidence_reliability():

    df = pd.read_csv(INPUT_FILE)

    df["evidence_group"] = pd.cut(
        df["distinct_dates"],
        bins=[0, 2, 5, 8, float("inf")],
        labels=[
            "LOW_EVIDENCE",
            "MODERATE_EVIDENCE",
            "GOOD_EVIDENCE",
            "HIGH_EVIDENCE"
        ]
    )

    # Calculate descriptive variability across evidence groups
    summary = df.groupby(
        "evidence_group",
        observed=False
    ).agg(
        learner_contexts=("unified_learner_id", "count"),

        distinct_dates_mean=("distinct_dates", "mean"),

        progression_mean=(
            "net_progression_change", "mean"
        ),

        progression_std=(
            "net_progression_change", "std"
        ),

        progression_median=(
            "net_progression_change", "median"
        ),

        progression_q1=(
            "net_progression_change",
            lambda x: x.quantile(0.25)
        ),

        progression_q3=(
            "net_progression_change",
            lambda x: x.quantile(0.75)
        ),

        improvement_mean=(
            "improvement_percentage", "mean"
        ),

        improvement_std=(
            "improvement_percentage", "std"
        )
    )

    print("\nEVIDENCE-BASED PROGRESSION VARIABILITY")

    print(summary.round(3))

    summary.to_csv(OUTPUT_FILE)

    print("\nReliability analysis saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    analyze_evidence_reliability()

    print("\nEvidence reliability analysis completed.")