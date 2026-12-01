import pandas as pd
from pathlib import Path
from scipy.stats import kruskal, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

COMPOSITION_FILE = (
    PROCESSED_PATH / "lpri_assessment_type_coverage.csv"
)

PROGRESSION_FILE = (
    PROCESSED_PATH / "lpri_evidence_eligibility.csv"
)

TEMPORAL_FILE = (
    PROCESSED_PATH / "lpri_temporal_coverage_analysis.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lpri_assessment_composition_bias.csv"
)

OUTPUT_TEST_FILE = (
    PROCESSED_PATH / "lpri_assessment_composition_tests.csv"
)


def analyze_composition_bias():

    composition = pd.read_csv(COMPOSITION_FILE)
    progression = pd.read_csv(PROGRESSION_FILE)
    temporal = pd.read_csv(TEMPORAL_FILE)

    # Integrate assessment composition and progression features.
    df = progression.merge(
        composition,
        on="unified_learner_id",
        how="left",
        validate="one_to_one"
    )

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

    df["assessment_type_combination"] = (
        df["assessment_type_combination"]
        .fillna("NO_VALID_SCORED_ASSESSMENTS")
    )

    # Keep groups with at least 3 distinct assessment dates.
    eligible = df[
        df["distinct_dates"] >= 3
    ].copy()

    features = [
        "net_progression_change",
        "improvement_percentage",
        "progression_slope_per_day",
        "average_absolute_change"
    ]

    print("\nASSESSMENT COMPOSITION BIAS ANALYSIS")

    print("\nEligible learner contexts:", len(eligible))

    # Descriptive comparison.
    summary = (
        eligible.groupby(
            "assessment_type_combination",
            observed=True
        )[features]
        .agg(["count", "mean", "median", "std"])
    )

    print("\nPROGRESSION FEATURES BY ASSESSMENT COMPOSITION")

    print(summary.round(3).to_string())

    summary.to_csv(OUTPUT_FILE)

    # Non-parametric group comparisons.
    test_results = []

    for feature in features:

        groups = []

        for name, group in eligible.groupby(
            "assessment_type_combination",
            observed=True
        ):

            values = group[feature].dropna()

            if len(values) >= 2:
                groups.append((name, values))

        if len(groups) >= 2:

            statistic, p_value = kruskal(
                *[values for name, values in groups]
            )

            total_n = sum(len(values) for name, values in groups)
            group_count = len(groups)

            # Kruskal-Wallis epsilon-squared effect size.
            epsilon_squared = (
                statistic - group_count + 1
            ) / (
                total_n - group_count
            )

            epsilon_squared = max(0, epsilon_squared)

            test_results.append({

                "feature": feature,
                "groups_compared": group_count,
                "observations": total_n,
                "kruskal_statistic": statistic,
                "p_value": p_value,
                "epsilon_squared": epsilon_squared

            })

    test_df = pd.DataFrame(test_results)

    print("\nKRUSKAL-WALLIS GROUP COMPARISON")

    print(test_df.round(5).to_string(index=False))

    # Explore relationship between assessment type count
    # and temporal coverage.
    correlation_df = eligible[
        [
            "assessment_type_count",
            "distinct_dates",
            "temporal_span_days"
        ]
    ].dropna()

    correlation_results = []

    for column in [
        "distinct_dates",
        "temporal_span_days"
    ]:

        rho, p_value = spearmanr(
            correlation_df["assessment_type_count"],
            correlation_df[column]
        )

        correlation_results.append({

            "variable": column,
            "spearman_correlation": rho,
            "p_value": p_value

        })

    correlation_df_results = pd.DataFrame(
        correlation_results
    )

    print("\nASSESSMENT DIVERSITY RELATIONSHIPS")

    print(
        correlation_df_results.round(5).to_string(index=False)
    )

    test_df.to_csv(
        OUTPUT_TEST_FILE,
        index=False
    )

    print("\nFiles saved:")
    print(OUTPUT_FILE)
    print(OUTPUT_TEST_FILE)


if __name__ == "__main__":

    analyze_composition_bias()

    print("\nAssessment composition bias analysis completed.")
