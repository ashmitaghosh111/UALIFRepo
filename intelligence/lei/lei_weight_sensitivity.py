import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr

print("=" * 75)
print("UALIF - LEI WEIGHTING SENSITIVITY ANALYSIS")
print("=" * 75)

# ---------------------------------------------------------
# 1. DEFINE PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = (
    PROJECT_ROOT / "dataset" / "processed"
)

# ---------------------------------------------------------
# 2. LOAD EXISTING COMPONENT DATASETS
# ---------------------------------------------------------

print("\n1. LOADING COMPONENT DATASETS")
print("-" * 75)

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
# 3. SELECT REQUIRED FEATURES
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
        "normalized_activity_diversity"
    ]
].copy()

volume_features = volume[
    [
        "unified_learner_id",
        "clicks_cohort_percentile"
    ]
].copy()

# ---------------------------------------------------------
# 4. MERGE COMPONENT DATASETS
# ---------------------------------------------------------

print("\n2. MERGING LEARNING ENGAGEMENT COMPONENTS")
print("-" * 75)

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

print("Merged dataset shape:", df.shape)

# ---------------------------------------------------------
# 5. CREATE THREE NORMALIZED LEI COMPONENTS
# ---------------------------------------------------------

print("\n3. PREPARING LEI COMPONENTS")
print("-" * 75)

# Engagement volume: cohort percentile
df["engagement_volume"] = (
    df["clicks_cohort_percentile"]
)

# Activity breadth: cohort percentile
df["activity_breadth"] = (
    df["breadth_cohort_percentile"]
)

# Activity evenness: normalized Shannon entropy
# Convert from 0-1 scale to 0-100 scale
df["activity_evenness"] = (
    df["normalized_activity_diversity"] * 100
)

components = [
    "engagement_volume",
    "activity_breadth",
    "activity_evenness"
]

df = df.dropna(subset=components).copy()

print("Valid learner contexts:", len(df))

# ---------------------------------------------------------
# 6. DEFINE WEIGHTING SCENARIOS
# ---------------------------------------------------------

print("\n4. DEFINING WEIGHTING SCENARIOS")
print("-" * 75)

scenarios = {
    "Scenario A - Volume Emphasis": (0.50, 0.30, 0.20),
    "Scenario B - Balanced Volume Breadth": (0.40, 0.40, 0.20),
    "Scenario C - Evenness Emphasis": (0.40, 0.30, 0.30),
    "Scenario D - Equal Weight": (1/3, 1/3, 1/3),
    "Scenario E - Strong Volume Emphasis": (0.60, 0.25, 0.15)
}

scenario_columns = {}

for name, weights in scenarios.items():

    volume_weight, breadth_weight, evenness_weight = weights

    column_name = (
        name.split(" - ")[0]
        .lower()
        .replace(" ", "_")
    )

    scenario_columns[name] = column_name

    df[column_name] = (
        volume_weight * df["engagement_volume"]
        + breadth_weight * df["activity_breadth"]
        + evenness_weight * df["activity_evenness"]
    )

    print(
        f"{name}: "
        f"Volume={volume_weight:.4f}, "
        f"Breadth={breadth_weight:.4f}, "
        f"Evenness={evenness_weight:.4f}"
    )

# ---------------------------------------------------------
# 7. RANK STABILITY ANALYSIS
# ---------------------------------------------------------

print("\n5. RANK STABILITY ANALYSIS")
print("-" * 75)

baseline_column = scenario_columns[
    "Scenario D - Equal Weight"
]

rank_results = []

for name, column_name in scenario_columns.items():

    rho, p_value = spearmanr(
        df[baseline_column],
        df[column_name]
    )

    rank_results.append({
        "scenario": name,
        "spearman_vs_equal_weight": rho,
        "p_value": p_value,
        "sample_size": len(df)
    })

    print(f"\n{name}")
    print(f"Spearman correlation: {rho:.4f}")

    if p_value < 0.001:
        print("P-value: < 0.001")
    else:
        print(f"P-value: {p_value:.6f}")

rank_df = pd.DataFrame(rank_results)

# ---------------------------------------------------------
# 8. TOP QUARTILE OVERLAP ANALYSIS
# ---------------------------------------------------------

print("\n6. TOP QUARTILE OVERLAP ANALYSIS")
print("-" * 75)

top_quartile_count = int(
    np.ceil(len(df) * 0.25)
)

baseline_top = set(
    df.nlargest(
        top_quartile_count,
        baseline_column
    )["unified_learner_id"]
)

overlap_results = []

for name, column_name in scenario_columns.items():

    scenario_top = set(
        df.nlargest(
            top_quartile_count,
            column_name
        )["unified_learner_id"]
    )

    common = len(
        baseline_top.intersection(scenario_top)
    )

    overlap_percentage = (
        common / len(baseline_top)
    ) * 100

    overlap_results.append({
        "scenario": name,
        "baseline_top_quartile": len(baseline_top),
        "scenario_top_quartile": len(scenario_top),
        "common_contexts": common,
        "overlap_percentage": overlap_percentage
    })

    print(
        f"{name}: "
        f"{overlap_percentage:.2f}% overlap "
        f"({common}/{len(baseline_top)})"
    )

overlap_df = pd.DataFrame(overlap_results)

# ---------------------------------------------------------
# 9. SCORE DISTRIBUTION ANALYSIS
# ---------------------------------------------------------

print("\n7. LEI SCORE DISTRIBUTION")
print("-" * 75)

score_results = []

for name, column_name in scenario_columns.items():

    score_results.append({
        "scenario": name,
        "mean": df[column_name].mean(),
        "median": df[column_name].median(),
        "standard_deviation": df[column_name].std(),
        "minimum": df[column_name].min(),
        "maximum": df[column_name].max()
    })

score_df = pd.DataFrame(score_results)

print(
    score_df.round(3).to_string(index=False)
)

# ---------------------------------------------------------
# 10. COMPONENT CONTRIBUTION ANALYSIS
# ---------------------------------------------------------

print("\n8. WEIGHT CONTRIBUTION ANALYSIS")
print("-" * 75)

contribution_results = []

for name, weights in scenarios.items():

    volume_weight, breadth_weight, evenness_weight = weights

    contribution_results.append({
        "scenario": name,
        "volume_weight_percentage": volume_weight * 100,
        "breadth_weight_percentage": breadth_weight * 100,
        "evenness_weight_percentage": evenness_weight * 100
    })

contribution_df = pd.DataFrame(
    contribution_results
)

print(
    contribution_df.round(2).to_string(index=False)
)

# ---------------------------------------------------------
# 11. SAVE ALL RESULTS
# ---------------------------------------------------------

print("\n9. SAVING ANALYSIS RESULTS")
print("-" * 75)

rank_file = (
    PROCESSED_PATH /
    "lei_weight_sensitivity_rankings.csv"
)

overlap_file = (
    PROCESSED_PATH /
    "lei_weight_sensitivity_overlap.csv"
)

distribution_file = (
    PROCESSED_PATH /
    "lei_weight_sensitivity_distribution.csv"
)

contribution_file = (
    PROCESSED_PATH /
    "lei_weight_sensitivity_contributions.csv"
)

scores_file = (
    PROCESSED_PATH /
    "lei_weight_sensitivity_scores.csv"
)

rank_df.to_csv(rank_file, index=False)

overlap_df.to_csv(overlap_file, index=False)

score_df.to_csv(distribution_file, index=False)

contribution_df.to_csv(
    contribution_file,
    index=False
)

df.to_csv(scores_file, index=False)

print("Saved:")
print(rank_file)
print(overlap_file)
print(distribution_file)
print(contribution_file)
print(scores_file)

print("\nLEI WEIGHTING SENSITIVITY ANALYSIS COMPLETED")
print("=" * 75)
