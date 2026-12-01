import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr

print("=" * 75)
print("UALIF - LEI RELIABILITY AND EVIDENCE SUFFICIENCY VALIDATION")
print("=" * 75)

# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

# ---------------------------------------------------------
# 2. LOAD DATASETS
# ---------------------------------------------------------

print("\n1. LOADING DATASETS")
print("-" * 75)

lei = pd.read_csv(
    PROCESSED_PATH / "lei_weight_sensitivity_scores.csv"
)

diversity = pd.read_csv(
    PROCESSED_PATH / "lei_activity_diversity_features.csv"
)

print("LEI dataset:", lei.shape)
print("Diversity dataset:", diversity.shape)

# ---------------------------------------------------------
# 3. MERGE EVIDENCE INFORMATION
# ---------------------------------------------------------

print("\n2. MERGING LEI AND EVIDENCE DATA")
print("-" * 75)

evidence = diversity[
    [
        "unified_learner_id",
        "total_activity_interactions",
        "total_activity_clicks",
        "total_activity_types",
        "normalized_activity_diversity"
    ]
].copy()

df = lei.merge(
    evidence,
    on="unified_learner_id",
    how="inner",
    validate="one_to_one"
)

df = df.dropna(
    subset=[
        "scenario_d",
        "total_activity_interactions"
    ]
).copy()

df["lei_score"] = df["scenario_d"]

print("Merged dataset:", df.shape)
print("Valid learner contexts:", len(df))

# ---------------------------------------------------------
# 4. DEFINE EVIDENCE LEVELS
# ---------------------------------------------------------

print("\n3. EVIDENCE LEVEL DISTRIBUTION")
print("-" * 75)

df["evidence_level"] = pd.cut(
    df["total_activity_interactions"],
    bins=[0, 10, 25, 50, 100, np.inf],
    labels=[
        "Very Low (1-10)",
        "Low (11-25)",
        "Moderate (26-50)",
        "High (51-100)",
        "Very High (>100)"
    ],
    include_lowest=True
)

evidence_summary = (
    df.groupby(
        "evidence_level",
        observed=False
    )
    .agg(
        learner_contexts=("unified_learner_id", "count"),
        mean_interactions=("total_activity_interactions", "mean"),
        median_interactions=("total_activity_interactions", "median"),
        mean_lei=("lei_score", "mean"),
        median_lei=("lei_score", "median"),
        std_lei=("lei_score", "std"),
        mean_volume=("engagement_volume", "mean"),
        mean_breadth=("activity_breadth", "mean"),
        mean_evenness=("activity_evenness", "mean")
    )
    .reset_index()
)

print(evidence_summary.round(3).to_string(index=False))

# ---------------------------------------------------------
# 5. RELATIONSHIP BETWEEN EVIDENCE AND LEI
# ---------------------------------------------------------

print("\n4. EVIDENCE AND LEI RELATIONSHIP")
print("-" * 75)

rho, p_value = spearmanr(
    df["total_activity_interactions"],
    df["lei_score"]
)

print(f"Interactions vs LEI Spearman correlation: {rho:.4f}")

if p_value < 0.001:
    print("P-value: < 0.001")
else:
    print(f"P-value: {p_value:.6f}")

# ---------------------------------------------------------
# 6. THRESHOLD-BASED COVERAGE ANALYSIS
# ---------------------------------------------------------

print("\n5. MINIMUM EVIDENCE THRESHOLD ANALYSIS")
print("-" * 75)

thresholds = [1, 5, 10, 25, 50, 100]

total_contexts = len(df)

threshold_results = []

for threshold in thresholds:

    eligible = df[
        df["total_activity_interactions"] >= threshold
    ].copy()

    eligible_count = len(eligible)

    coverage = (
        eligible_count / total_contexts
    ) * 100

    excluded = total_contexts - eligible_count

    threshold_results.append({
        "minimum_interactions": threshold,
        "eligible_contexts": eligible_count,
        "excluded_contexts": excluded,
        "coverage_percentage": coverage,
        "coverage_loss_percentage": 100 - coverage,
        "mean_lei": eligible["lei_score"].mean(),
        "median_lei": eligible["lei_score"].median(),
        "lei_std": eligible["lei_score"].std()
    })

    print(
        f"Threshold >= {threshold}: "
        f"{eligible_count} contexts | "
        f"Coverage: {coverage:.2f}% | "
        f"Excluded: {excluded}"
    )

threshold_df = pd.DataFrame(threshold_results)

# ---------------------------------------------------------
# 7. TOP QUARTILE CLASSIFICATION STABILITY
# ---------------------------------------------------------

print("\n6. TOP QUARTILE CLASSIFICATION STABILITY")
print("-" * 75)

full_top_count = int(
    np.ceil(total_contexts * 0.25)
)

full_top = set(
    df.nlargest(
        full_top_count,
        "lei_score"
    )["unified_learner_id"]
)

classification_results = []

for threshold in thresholds:

    eligible = df[
        df["total_activity_interactions"] >= threshold
    ].copy()

    if len(eligible) < 4:
        continue

    eligible_top_count = int(
        np.ceil(len(eligible) * 0.25)
    )

    eligible_top = set(
        eligible.nlargest(
            eligible_top_count,
            "lei_score"
        )["unified_learner_id"]
    )

    # Full-population top quartile restricted
    # to the eligible population
    restricted_full_top = (
        full_top.intersection(
            set(eligible["unified_learner_id"])
        )
    )

    common = len(
        restricted_full_top.intersection(eligible_top)
    )

    overlap = (
        common / len(eligible_top)
    ) * 100 if eligible_top else 0

    classification_results.append({
        "minimum_interactions": threshold,
        "eligible_contexts": len(eligible),
        "eligible_top_quartile": len(eligible_top),
        "restricted_full_top_quartile": len(restricted_full_top),
        "common_top_quartile_contexts": common,
        "top_quartile_overlap_percentage": overlap
    })

    print(
        f"Threshold >= {threshold}: "
        f"Top-quartile overlap = {overlap:.2f}%"
    )

classification_df = pd.DataFrame(
    classification_results
)

# ---------------------------------------------------------
# 8. COMPONENT DISTRIBUTION BY EVIDENCE LEVEL
# ---------------------------------------------------------

print("\n7. COMPONENT DISTRIBUTION BY EVIDENCE LEVEL")
print("-" * 75)

component_summary = (
    df.groupby(
        "evidence_level",
        observed=False
    )
    .agg(
        mean_volume=("engagement_volume", "mean"),
        mean_breadth=("activity_breadth", "mean"),
        mean_evenness=("activity_evenness", "mean"),
        mean_lei=("lei_score", "mean"),
        contexts=("unified_learner_id", "count")
    )
    .reset_index()
)

print(component_summary.round(3).to_string(index=False))

# ---------------------------------------------------------
# 9. SAVE RESULTS
# ---------------------------------------------------------

print("\n8. SAVING RESULTS")
print("-" * 75)

evidence_summary.to_csv(
    PROCESSED_PATH / "lei_reliability_evidence_summary.csv",
    index=False
)

threshold_df.to_csv(
    PROCESSED_PATH / "lei_reliability_threshold_analysis.csv",
    index=False
)

classification_df.to_csv(
    PROCESSED_PATH / "lei_reliability_classification_stability.csv",
    index=False
)

component_summary.to_csv(
    PROCESSED_PATH / "lei_reliability_component_summary.csv",
    index=False
)

print("Saved:")
print("lei_reliability_evidence_summary.csv")
print("lei_reliability_threshold_analysis.csv")
print("lei_reliability_classification_stability.csv")
print("lei_reliability_component_summary.csv")

print("\nLEI RELIABILITY VALIDATION COMPLETED")
print("=" * 75)
