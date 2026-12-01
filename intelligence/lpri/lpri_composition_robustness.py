import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

COMPOSITION_FILE = (
    PROCESSED_PATH / "lpri_assessment_type_coverage.csv"
)

PROGRESSION_FILE = (
    PROCESSED_PATH / "lpri_evidence_eligibility.csv"
)

OUTPUT_SUMMARY = (
    PROCESSED_PATH / "lpri_composition_robustness_summary.csv"
)

OUTPUT_CORRELATION = (
    PROCESSED_PATH / "lpri_composition_robustness_correlations.csv"
)


def analyze_composition_robustness():

    composition = pd.read_csv(COMPOSITION_FILE)
    progression = pd.read_csv(PROGRESSION_FILE)

    # Merge assessment composition with progression features.
    df = progression.merge(
        composition[
            [
                "unified_learner_id",
                "assessment_type_combination"
            ]
        ],
        on="unified_learner_id",
        how="left",
        validate="one_to_one"
    )

    # Retain contexts with at least three distinct assessment dates.
    df = df[df["distinct_dates"] >= 3].copy()

    df["assessment_type_combination"] = (
        df["assessment_type_combination"]
        .fillna("NO_VALID_SCORED_ASSESSMENTS")
    )

    features = [
        "net_progression_change",
        "improvement_percentage",
        "progression_slope_per_day",
        "average_absolute_change"
    ]

    summary_results = []
    correlation_results = []

    print("\nLPrI COMPOSITION ROBUSTNESS ANALYSIS")

    print("\nEligible learner contexts:", len(df))

    for group_name, group in df.groupby(
        "assessment_type_combination",
        observed=True
    ):

        print(f"\nASSESSMENT GROUP: {group_name}")
        print("Learner contexts:", len(group))

        summary = {
            "assessment_type_combination": group_name,
            "learner_contexts": len(group)
        }

        for feature in features:

            values = group[feature].dropna()

            summary[f"{feature}_count"] = len(values)
            summary[f"{feature}_mean"] = values.mean()
            summary[f"{feature}_median"] = values.median()
            summary[f"{feature}_std"] = values.std()

        summary_results.append(summary)

        # Test whether proposed LPrI dimensions remain associated
        # within each assessment composition group.
        correlation_pairs = [
            (
                "net_progression_change",
                "improvement_percentage"
            ),
            (
                "net_progression_change",
                "progression_slope_per_day"
            ),
            (
                "improvement_percentage",
                "progression_slope_per_day"
            )
        ]

        for feature_a, feature_b in correlation_pairs:

            pair_data = group[
                [feature_a, feature_b]
            ].dropna()

            if len(pair_data) >= 30:

                rho, p_value = spearmanr(
                    pair_data[feature_a],
                    pair_data[feature_b]
                )

                correlation_results.append({

                    "assessment_type_combination": group_name,
                    "feature_1": feature_a,
                    "feature_2": feature_b,
                    "observations": len(pair_data),
                    "spearman_correlation": rho,
                    "p_value": p_value

                })

    summary_df = pd.DataFrame(summary_results)

    correlation_df = pd.DataFrame(correlation_results)

    print("\n\nPROGRESSION FEATURE SUMMARY")

    print(
        summary_df.round(3).to_string(index=False)
    )

    print("\n\nWITHIN-GROUP DIMENSION CORRELATIONS")

    print(
        correlation_df.round(5).to_string(index=False)
    )

    summary_df.to_csv(
        OUTPUT_SUMMARY,
        index=False
    )

    correlation_df.to_csv(
        OUTPUT_CORRELATION,
        index=False
    )

    print("\nFiles saved:")
    print(OUTPUT_SUMMARY)
    print(OUTPUT_CORRELATION)


if __name__ == "__main__":

    analyze_composition_robustness()

    print("\nComposition robustness analysis completed.")
