import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr

print("=" * 75)
print("UALIF - LEI COMPONENT RELATIONSHIP ANALYSIS")
print("=" * 75)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

# ---------------------------------------------------------
# 1. LOAD DATASETS
# ---------------------------------------------------------

print("\n1. Loading datasets...")

breadth = pd.read_csv(
    PROCESSED_PATH / "lei_breadth_normalization_results.csv"
)

diversity = pd.read_csv(
    PROCESSED_PATH / "lei_activity_diversity_features.csv"
)

volume = pd.read_csv(
    PROCESSED_PATH / "lei_volume_normalization_comparison.csv"
)

print("Breadth dataset:", breadth.shape)
print("Diversity dataset:", diversity.shape)
print("Volume dataset:", volume.shape)

# ---------------------------------------------------------
# 2. SELECT REQUIRED FEATURES
# ---------------------------------------------------------

breadth_features = breadth[
    [
        "unified_learner_id",
        "breadth_cohort_percentile"
    ]
].copy()

diversity_features = diversity[
    [
        "unified_learner_id",
        "normalized_activity_diversity",
        "activity_entropy",
        "total_activity_interactions"
    ]
].copy()

volume_features = volume[
    [
        "unified_learner_id",
        "clicks_cohort_percentile",
        "interactions_cohort_percentile"
    ]
].copy()

# ---------------------------------------------------------
# 3. MERGE FEATURES
# ---------------------------------------------------------

df = breadth_features.merge(
    diversity_features,
    on="unified_learner_id",
    how="inner",
    validate="one_to_one"
)

df = df.merge(
    volume_features,
    on="unified_learner_id",
    how="inner",
    validate="one_to_one"
)

print("\nMerged dataset shape:", df.shape)

# ---------------------------------------------------------
# 4. DEFINE CANDIDATE LEI COMPONENTS
# ---------------------------------------------------------

df["engagement_volume"] = df["clicks_cohort_percentile"]

df["activity_breadth"] = df["breadth_cohort_percentile"]

df["activity_evenness"] = (
    df["normalized_activity_diversity"] * 100
)

# ---------------------------------------------------------
# 5. CORRELATION ANALYSIS
# ---------------------------------------------------------

components = [
    "engagement_volume",
    "activity_breadth",
    "activity_evenness"
]

print("\n2. COMPONENT CORRELATION ANALYSIS")
print("-" * 65)

correlation_results = []

for i in range(len(components)):
    for j in range(i + 1, len(components)):

        x = components[i]
        y = components[j]

        valid = df[[x, y]].dropna()

        rho, p_value = spearmanr(
            valid[x],
            valid[y]
        )

        correlation_results.append({
            "component_1": x,
            "component_2": y,
            "spearman_correlation": rho,
            "p_value": p_value,
            "sample_size": len(valid)
        })

        print(f"\n{x} vs {y}")
        print(f"Spearman correlation: {rho:.4f}")
        print(f"P-value: {p_value:.6g}")
        print(f"Sample size: {len(valid)}")

correlation_df = pd.DataFrame(correlation_results)

# ---------------------------------------------------------
# 6. CORRELATION MATRIX
# ---------------------------------------------------------

print("\n3. CORRELATION MATRIX")
print("-" * 65)

correlation_matrix = df[components].corr(method="spearman")

print(correlation_matrix.round(4).to_string())

# ---------------------------------------------------------
# 7. ENGAGEMENT EVIDENCE SUFFICIENCY
# ---------------------------------------------------------

print("\n4. EVIDENCE SUFFICIENCY ANALYSIS")
print("-" * 65)

interaction_summary = df["total_activity_interactions"].describe(
    percentiles=[0.25, 0.50, 0.75]
)

print(interaction_summary)

df["evidence_level"] = pd.cut(
    df["total_activity_interactions"],
    bins=[-1, 10, 25, 50, 100, np.inf],
    labels=[
        "Very Low",
        "Low",
        "Moderate",
        "High",
        "Very High"
    ]
)

evidence_summary = (
    df.groupby(
        "evidence_level",
        observed=False
    )
    .agg(
        learner_contexts=("unified_learner_id", "count"),
        mean_volume=("engagement_volume", "mean"),
        mean_breadth=("activity_breadth", "mean"),
        mean_evenness=("activity_evenness", "mean")
    )
    .reset_index()
)

print("\nEvidence-level comparison:")
print(evidence_summary.to_string(index=False))

# ---------------------------------------------------------
# 8. SAVE RESULTS
# ---------------------------------------------------------

correlation_file = (
    PROCESSED_PATH / "lei_component_correlations.csv"
)

matrix_file = (
    PROCESSED_PATH / "lei_component_correlation_matrix.csv"
)

evidence_file = (
    PROCESSED_PATH / "lei_component_evidence_summary.csv"
)

correlation_df.to_csv(correlation_file, index=False)

correlation_matrix.to_csv(matrix_file)

evidence_summary.to_csv(evidence_file, index=False)

print("\n5. OUTPUT FILES")
print("-" * 65)

print(correlation_file)
print(matrix_file)
print(evidence_file)

print("\nLEI COMPONENT RELATIONSHIP ANALYSIS COMPLETED")
print("=" * 75)
