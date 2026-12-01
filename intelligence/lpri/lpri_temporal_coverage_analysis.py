import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH / "lpri_date_level_features.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lpri_temporal_coverage_analysis.csv"
)


def analyze_temporal_coverage():

    df = pd.read_csv(INPUT_FILE)

    df["date"] = pd.to_numeric(
        df["date"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["date"]
    ).copy()

    df = df.sort_values(
        ["unified_learner_id", "date"]
    )

    summary = df.groupby(
        "unified_learner_id"
    ).agg(
        distinct_dates=("date", "nunique"),
        first_observed_day=("date", "min"),
        last_observed_day=("date", "max")
    )

    summary["temporal_span_days"] = (
        summary["last_observed_day"]
        - summary["first_observed_day"]
    )

    summary["temporal_coverage_status"] = "LIMITED"

    summary.loc[
        summary["temporal_span_days"] > 0,
        "temporal_coverage_status"
    ] = "MULTI_DAY_COVERAGE"

    print("\nTEMPORAL COVERAGE SUMMARY")

    print(
        summary[
            [
                "distinct_dates",
                "temporal_span_days"
            ]
        ].describe().round(3)
    )

    print("\nTEMPORAL COVERAGE STATUS")

    print(
        summary["temporal_coverage_status"]
        .value_counts()
    )

    print("\nTEMPORAL SPAN BY EVIDENCE GROUP")

    summary["evidence_group"] = pd.cut(
        summary["distinct_dates"],
        bins=[0, 2, 5, 8, float("inf")],
        labels=[
            "LOW_EVIDENCE",
            "MODERATE_EVIDENCE",
            "GOOD_EVIDENCE",
            "HIGH_EVIDENCE"
        ]
    )

    grouped = summary.groupby(
        "evidence_group",
        observed=False
    ).agg(
        learner_contexts=("distinct_dates", "count"),
        average_dates=("distinct_dates", "mean"),
        average_temporal_span=("temporal_span_days", "mean"),
        median_temporal_span=("temporal_span_days", "median"),
        maximum_temporal_span=("temporal_span_days", "max")
    )

    print(grouped.round(3))

    summary.to_csv(OUTPUT_FILE)

    print("\nTemporal coverage analysis saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    analyze_temporal_coverage()

    print("\nTemporal coverage analysis completed.")