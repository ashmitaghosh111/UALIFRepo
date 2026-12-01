import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr

print("=" * 70)
print("LEI ACTIVITY BREADTH NORMALIZATION")
print("=" * 70)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

# Load activity diversity features
diversity = pd.read_csv(
    PROCESSED_PATH / "lei_activity_diversity_features.csv"
)

# Load ULP to retrieve course identifiers
ulp = pd.read_csv(
    PROCESSED_PATH / "unified_learner_profile.csv"
)

# Retain the required identifiers
ulp_context = ulp[
    [
        "unified_learner_id",
        "code_module",
        "code_presentation"
    ]
].drop_duplicates(subset=["unified_learner_id"])

# Merge course identifiers into diversity features
df = diversity.merge(
    ulp_context,
    on="unified_learner_id",
    how="left",
    validate="one_to_one"
)

print("\nDataset shape:", df.shape)
print("Missing course identifiers:",
      df[["code_module", "code_presentation"]].isna().any(axis=1).sum())

# Global percentile ranking
df["breadth_global_percentile"] = (
    df["total_activity_types"].rank(pct=True) * 100
)

# Module-presentation percentile ranking
df["breadth_cohort_percentile"] = (
    df.groupby(
        ["code_module", "code_presentation"]
    )["total_activity_types"]
    .rank(pct=True) * 100
)

# Compare global and cohort rankings
rho, p_value = spearmanr(
    df["breadth_global_percentile"],
    df["breadth_cohort_percentile"]
)

print("\nNORMALIZATION COMPARISON")
print("-" * 50)
print(f"Spearman correlation: {rho:.4f}")
print(f"P-value: {p_value:.6g}")

# Cohort summary
cohort_summary = (
    df.groupby(["code_module", "code_presentation"])
    .agg(
        learner_contexts=("unified_learner_id", "count"),
        mean_activity_types=("total_activity_types", "mean"),
        median_activity_types=("total_activity_types", "median"),
        min_activity_types=("total_activity_types", "min"),
        max_activity_types=("total_activity_types", "max")
    )
    .reset_index()
)

print("\nCOHORT SUMMARY")
print("-" * 50)
print(cohort_summary.to_string(index=False))

# Top-quartile overlap
global_top = set(
    df.loc[
        df["breadth_global_percentile"] >= 75,
        "unified_learner_id"
    ]
)

cohort_top = set(
    df.loc[
        df["breadth_cohort_percentile"] >= 75,
        "unified_learner_id"
    ]
)

overlap = len(global_top.intersection(cohort_top))
total_global_top = len(global_top)

print("\nTOP QUARTILE OVERLAP")
print("-" * 50)
print("Global top quartile:", total_global_top)
print("Cohort top quartile:", len(cohort_top))
print("Common contexts:", overlap)

if total_global_top > 0:
    print(
        "Overlap percentage:",
        round(overlap / total_global_top * 100, 2),
        "%"
    )

# Save detailed results
output_file = PROCESSED_PATH / "lei_breadth_normalization_results.csv"

df.to_csv(output_file, index=False)

cohort_file = PROCESSED_PATH / "lei_breadth_cohort_summary.csv"
cohort_summary.to_csv(cohort_file, index=False)

print("\nFiles saved:")
print(output_file)
print(cohort_file)

print("\nLEI BREADTH NORMALIZATION COMPLETED")
print("=" * 70)
