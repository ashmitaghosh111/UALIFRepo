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
    PROCESSED_PATH / "lpri_temporal_progression_relationship.csv"
)


def analyze_temporal_progression():

    df = pd.read_csv(INPUT_FILE)

    temporal = pd.read_csv(TEMPORAL_FILE)

    # Merge temporal coverage with progression features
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

    # Analyse contexts with at least two distinct dates
    df = df[
        df["distinct_dates"] >= 2
    ].copy()

    # Divide temporal coverage into exploratory groups
    df["temporal_group"] = pd.cut(
        df["temporal_span_days"],
        bins=[0, 60, 120, 180, 240],
        labels=[
            "SHORT_SPAN_1_TO_60",
            "MODERATE_SPAN_61_TO_120",
            "LONG_SPAN_121_TO_180",
            "EXTENDED_SPAN_181_TO_240"
        ],
        include_lowest=True
    )

    print("\nLEARNER DISTRIBUTION BY TEMPORAL SPAN")

    print(
        df["temporal_group"]
        .value_counts()
        .sort_index()
    )

    print("\nTEMPORAL SPAN AND PROGRESSION")

    summary = df.groupby(
        "temporal_group",
        observed=False
    ).agg(
        learner_contexts=(
            "unified_learner_id", "count"
        ),

        average_temporal_span=(
            "temporal_span_days", "mean"
        ),

        average_distinct_dates=(
            "distinct_dates", "mean"
        ),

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
        )
    )

    print(summary.round(3))

    print("\nCORRELATION WITH TEMPORAL COVERAGE")

    correlation_features = [
        "temporal_span_days",
        "distinct_dates",
        "net_progression_change",
        "improvement_percentage",
        "progression_slope_per_day"
    ]

    print(
        df[correlation_features]
        .corr(method="spearman")
        .round(3)
    )

    summary.to_csv(OUTPUT_FILE)

    print("\nAnalysis saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    analyze_temporal_progression()

    print("\nTemporal progression relationship analysis completed.")