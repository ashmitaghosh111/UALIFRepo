import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH /
    "lei_activity_diversity_features.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH /
    "lei_diversity_robustness_results.csv"
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 70)
print("LEI ACTIVITY DIVERSITY ROBUSTNESS ANALYSIS")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

# --------------------------------------------------
# 1. EVIDENCE SUFFICIENCY GROUPS
# --------------------------------------------------

df["evidence_group"] = pd.cut(
    df["total_activity_interactions"],
    bins=[0, 10, 25, 50, 100, float("inf")],
    labels=[
        "1-10",
        "11-25",
        "26-50",
        "51-100",
        "Above 100"
    ]
)

print("\n1. Evidence sufficiency analysis")

evidence_summary = (
    df.groupby("evidence_group", observed=False)
    .agg(
        Learner_Contexts=("unified_learner_id", "count"),
        Mean_Interactions=("total_activity_interactions", "mean"),
        Median_Interactions=("total_activity_interactions", "median"),
        Mean_Activity_Types=("total_activity_types", "mean"),
        Mean_Normalized_Entropy=(
            "normalized_activity_diversity",
            "mean"
        ),
        Median_Normalized_Entropy=(
            "normalized_activity_diversity",
            "median"
        )
    )
    .reset_index()
)

print(evidence_summary.round(3).to_string(index=False))


# --------------------------------------------------
# 2. DIVERSITY UNDER DIFFERENT THRESHOLDS
# --------------------------------------------------

print("\n2. Minimum interaction threshold comparison")

thresholds = [1, 5, 10, 25, 50, 100]

threshold_results = []

for threshold in thresholds:

    subset = df[
        df["total_activity_interactions"] >= threshold
    ]

    threshold_results.append({

        "Minimum_Interactions": threshold,

        "Eligible_Contexts": len(subset),

        "Coverage_Percentage": (
            len(subset) / len(df) * 100
        ),

        "Mean_Activity_Types": (
            subset["total_activity_types"].mean()
        ),

        "Mean_Normalized_Entropy": (
            subset["normalized_activity_diversity"].mean()
        ),

        "Median_Normalized_Entropy": (
            subset["normalized_activity_diversity"].median()
        )

    })

threshold_df = pd.DataFrame(threshold_results)

print(threshold_df.round(3).to_string(index=False))


# --------------------------------------------------
# 3. ACTIVITY BREADTH AND ENTROPY RELATIONSHIP
# --------------------------------------------------

print("\n3. Breadth and entropy correlation")

rho, p_value = spearmanr(
    df["total_activity_types"],
    df["normalized_activity_diversity"]
)

print("Spearman correlation:", round(rho, 4))
print("P-value:", p_value)


# --------------------------------------------------
# 4. ENTROPY DISTRIBUTION BY EVIDENCE THRESHOLD
# --------------------------------------------------

print("\n4. Entropy distribution after minimum evidence filtering")

for threshold in [10, 25, 50, 100]:

    subset = df[
        df["total_activity_interactions"] >= threshold
    ]

    print(f"\nMinimum interactions: {threshold}")
    print("Eligible contexts:", len(subset))

    print(
        subset["normalized_activity_diversity"]
        .describe()
        .round(3)
        .to_string()
    )


# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

threshold_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nResults saved to:")
print(OUTPUT_FILE)

print("\nLEI DIVERSITY ROBUSTNESS ANALYSIS COMPLETED")
