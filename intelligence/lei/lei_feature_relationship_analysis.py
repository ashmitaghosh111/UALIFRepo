import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr, pearsonr

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH /
    "lei_activity_diversity_features.csv"
)

OUTPUT_CORRELATION = (
    PROCESSED_PATH /
    "lei_feature_correlations.csv"
)

OUTPUT_VOLUME_GROUPS = (
    PROCESSED_PATH /
    "lei_activity_volume_groups.csv"
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 70)
print("LEI FEATURE RELATIONSHIP ANALYSIS")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

features = [
    "total_activity_types",
    "active_activity_types",
    "total_activity_clicks",
    "total_activity_interactions",
    "activity_entropy",
    "normalized_activity_diversity"
]

# --------------------------------------------------
# 1. DESCRIPTIVE STATISTICS
# --------------------------------------------------

print("\n1. Feature descriptive statistics")

print(
    df[features]
    .describe()
    .round(3)
    .to_string()
)


# --------------------------------------------------
# 2. SPEARMAN CORRELATION
# --------------------------------------------------

print("\n2. Spearman correlation analysis")

correlation_results = []

for feature_a in features:

    for feature_b in features:

        if feature_a >= feature_b:
            continue

        valid = df[[feature_a, feature_b]].dropna()

        rho, p_value = spearmanr(
            valid[feature_a],
            valid[feature_b]
        )

        correlation_results.append({

            "Feature_1": feature_a,
            "Feature_2": feature_b,
            "Spearman_Correlation": rho,
            "P_Value": p_value,
            "Sample_Size": len(valid)

        })

correlation_df = pd.DataFrame(correlation_results)

print(
    correlation_df.sort_values(
        "Spearman_Correlation",
        key=lambda x: x.abs(),
        ascending=False
    ).round(4).to_string(index=False)
)


# --------------------------------------------------
# 3. ACTIVITY VOLUME GROUP ANALYSIS
# --------------------------------------------------

print("\n3. Activity volume group analysis")

df["interaction_volume_group"] = pd.qcut(
    df["total_activity_interactions"],
    q=4,
    labels=[
        "Low",
        "Medium",
        "High",
        "Very High"
    ],
    duplicates="drop"
)

volume_summary = (
    df.groupby(
        "interaction_volume_group",
        observed=False
    )
    .agg(
        Learner_Contexts=("unified_learner_id", "count"),
        Mean_Interactions=("total_activity_interactions", "mean"),
        Median_Interactions=("total_activity_interactions", "median"),
        Mean_Activity_Types=("total_activity_types", "mean"),
        Mean_Entropy=("activity_entropy", "mean"),
        Mean_Normalized_Entropy=(
            "normalized_activity_diversity",
            "mean"
        )
    )
    .reset_index()
)

print(volume_summary.round(3).to_string(index=False))


# --------------------------------------------------
# 4. LOW INTERACTION CASE ANALYSIS
# --------------------------------------------------

print("\n4. Low interaction learner analysis")

low_interaction = df[
    df["total_activity_interactions"] <= 10
]

print("Contexts with 10 or fewer interactions:",
      len(low_interaction))

print(
    low_interaction[
        [
            "total_activity_types",
            "total_activity_interactions",
            "normalized_activity_diversity"
        ]
    ].describe().round(3)
)


# --------------------------------------------------
# 5. UNIQUE ACTIVITY BREADTH DISTRIBUTION
# --------------------------------------------------

print("\n5. Activity breadth distribution")

print(
    df["total_activity_types"]
    .value_counts()
    .sort_index()
    .to_string()
)


# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

correlation_df.to_csv(
    OUTPUT_CORRELATION,
    index=False
)

volume_summary.to_csv(
    OUTPUT_VOLUME_GROUPS,
    index=False
)

print("\nCorrelation output saved:")
print(OUTPUT_CORRELATION)

print("\nVolume group output saved:")
print(OUTPUT_VOLUME_GROUPS)

print("\nLEI FEATURE RELATIONSHIP ANALYSIS COMPLETED")
