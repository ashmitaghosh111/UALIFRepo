import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH /
    "harmonized_vle_engagement.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH /
    "lei_volume_normalization_comparison.csv"
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 70)
print("LEI ENGAGEMENT VOLUME NORMALIZATION")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

# --------------------------------------------------
# LOG TRANSFORMATION
# --------------------------------------------------

df["log_clicks"] = np.log1p(df["total_clicks"])

df["log_interactions"] = np.log1p(
    df["interaction_records"]
)

# --------------------------------------------------
# NORMALIZATION METHODS
# --------------------------------------------------

# Global percentile ranks
df["clicks_global_percentile"] = (
    df["log_clicks"].rank(pct=True) * 100
)

df["interactions_global_percentile"] = (
    df["log_interactions"].rank(pct=True) * 100
)


# Module-presentation percentile ranks
df["clicks_cohort_percentile"] = (
    df.groupby(
        ["code_module", "code_presentation"]
    )["log_clicks"]
    .rank(pct=True) * 100
)

df["interactions_cohort_percentile"] = (
    df.groupby(
        ["code_module", "code_presentation"]
    )["log_interactions"]
    .rank(pct=True) * 100
)


# --------------------------------------------------
# COMPARE NORMALIZATION METHODS
# --------------------------------------------------

print("\n1. Normalization statistics")

columns = [
    "clicks_global_percentile",
    "clicks_cohort_percentile",
    "interactions_global_percentile",
    "interactions_cohort_percentile"
]

print(
    df[columns]
    .describe()
    .round(3)
)


# --------------------------------------------------
# CORRELATION ANALYSIS
# --------------------------------------------------

print("\n2. Correlation between normalization methods")

pairs = [
    (
        "clicks_global_percentile",
        "clicks_cohort_percentile"
    ),
    (
        "interactions_global_percentile",
        "interactions_cohort_percentile"
    ),
    (
        "clicks_global_percentile",
        "interactions_global_percentile"
    ),
    (
        "clicks_cohort_percentile",
        "interactions_cohort_percentile"
    )
]

for first, second in pairs:

    rho, p_value = spearmanr(
        df[first],
        df[second]
    )

    print(
        f"{first} vs {second}: "
        f"Spearman rho={rho:.4f}, "
        f"p-value={p_value:.6g}"
    )


# --------------------------------------------------
# GROUP-LEVEL STATISTICS
# --------------------------------------------------

print("\n3. Module-presentation cohort analysis")

cohort_summary = (
    df.groupby(
        ["code_module", "code_presentation"]
    )
    .agg(
        Learner_Contexts=("unified_learner_id", "count"),
        Mean_Clicks=("total_clicks", "mean"),
        Median_Clicks=("total_clicks", "median"),
        Mean_Interactions=("interaction_records", "mean"),
        Median_Interactions=("interaction_records", "median")
    )
    .reset_index()
)

print("\nNumber of cohorts:", len(cohort_summary))

print(
    cohort_summary[
        [
            "Learner_Contexts",
            "Mean_Clicks",
            "Median_Clicks",
            "Mean_Interactions",
            "Median_Interactions"
        ]
    ].describe().round(3)
)


# --------------------------------------------------
# SAVE OUTPUT
# --------------------------------------------------

df.to_csv(OUTPUT_FILE, index=False)

print("\nOutput saved to:")
print(OUTPUT_FILE)

print("\nLEI VOLUME NORMALIZATION COMPLETED")
