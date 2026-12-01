import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH / "lpri_evidence_eligibility.csv"
)

TEMPORAL_FILE = (
    PROCESSED_PATH / "lpri_temporal_coverage_analysis.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lpri_evidence_threshold_sensitivity.csv"
)


def analyze_threshold_sensitivity():

    df = pd.read_csv(INPUT_FILE)

    temporal = pd.read_csv(TEMPORAL_FILE)

    # Integrate temporal coverage information
    df = df.merge(
        temporal[
            [
                "unified_learner_id",
                "temporal_span_days"
            ]
        ],
        on="unified_learner_id",
        how="left",
        validate="one_to_one"
    )

    if df["temporal_span_days"].isna().any():
        raise ValueError(
            "Some learner contexts have missing temporal coverage."
        )

    thresholds = [2, 3, 4, 5, 6]

    results = []

    for threshold in thresholds:

        subset = df[
            df["distinct_dates"] >= threshold
        ].copy()

        results.append({

            "minimum_distinct_dates": threshold,

            "eligible_contexts": len(subset),

            "coverage_percentage": (
                len(subset) / len(df) * 100
            ),

            "average_net_progression": (
                subset["net_progression_change"].mean()
            ),

            "median_net_progression": (
                subset["net_progression_change"].median()
            ),

            "average_improvement_percentage": (
                subset["improvement_percentage"].mean()
            ),

            "average_progression_slope": (
                subset["progression_slope_per_day"].mean()
            ),

            "average_temporal_span": (
                subset["temporal_span_days"].mean()
            )

        })

    result_df = pd.DataFrame(results)

    print("\nEVIDENCE THRESHOLD SENSITIVITY ANALYSIS")

    print(
        result_df.round(3).to_string(index=False)
    )

    result_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nAnalysis saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    analyze_threshold_sensitivity()

    print("\nEvidence threshold sensitivity analysis completed.")