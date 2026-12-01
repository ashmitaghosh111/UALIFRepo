import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr

# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH / "lci_corrected_normalized_features.csv"
)

SCORE_OUTPUT = (
    PROCESSED_PATH / "lci_weight_sensitivity_scores.csv"
)

SUMMARY_OUTPUT = (
    PROCESSED_PATH / "lci_weight_sensitivity_summary.csv"
)

RANKING_OUTPUT = (
    PROCESSED_PATH / "lci_weight_sensitivity_rankings.csv"
)

OVERLAP_OUTPUT = (
    PROCESSED_PATH / "lci_weight_sensitivity_overlap.csv"
)

# ==================================================
# 2. LOAD NORMALIZED FEATURES
# ==================================================

print("\nLoading normalized LCI features...")

df = pd.read_csv(INPUT_FILE)

print("Dataset dimensions:", df.shape)

# ==================================================
# 3. VALIDATE REQUIRED COLUMNS
# ==================================================

required_columns = [
    "unified_learner_id",
    "cohort_id",
    "relative_performance_stability",
    "temporal_performance_stability"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df["unified_learner_id"].duplicated().any():
    raise ValueError("Duplicate learner IDs detected.")

# ==================================================
# 4. VALIDATE COMPONENT VALUES
# ==================================================

components = [
    "relative_performance_stability",
    "temporal_performance_stability"
]

for component in components:

    df[component] = pd.to_numeric(
        df[component],
        errors="coerce"
    )

    if df[component].isna().any():
        raise ValueError(
            f"Missing values detected in {component}."
        )

    if not df[component].between(0, 100).all():
        raise ValueError(
            f"Values outside 0-100 detected in {component}."
        )

print("Both LCI components are valid.")

# ==================================================
# 5. DEFINE WEIGHT CONFIGURATIONS
# ==================================================

scenarios = {
    "A_BALANCED_50_50": (0.50, 0.50),
    "B_RELATIVE_60_40": (0.60, 0.40),
    "C_TEMPORAL_40_60": (0.40, 0.60),
    "D_RELATIVE_70_30": (0.70, 0.30),
    "E_TEMPORAL_30_70": (0.30, 0.70)
}

# ==================================================
# 6. CALCULATE LCI SCORES
# ==================================================

print("\nCalculating LCI scores...")

score_columns = []

for scenario, weights in scenarios.items():

    relative_weight, temporal_weight = weights

    score_column = f"LCI_{scenario}"

    df[score_column] = (
        relative_weight
        * df["relative_performance_stability"]
        +
        temporal_weight
        * df["temporal_performance_stability"]
    )

    score_columns.append(score_column)

    print(
        f"{scenario}: "
        f"Relative={relative_weight:.0%}, "
        f"Temporal={temporal_weight:.0%}"
    )

# ==================================================
# 7. CALCULATE WITHIN-COHORT RANKS
# ==================================================

print("\nCalculating cohort-level rankings...")

for scenario in scenarios:

    score_column = f"LCI_{scenario}"

    rank_column = f"RANK_{scenario}"

    df[rank_column] = (
        df.groupby("cohort_id")[score_column]
        .rank(method="average", ascending=False)
    )

    percentile_column = f"PERCENTILE_{scenario}"

    df[percentile_column] = (
        df.groupby("cohort_id")[score_column]
        .rank(method="average", pct=True)
    )

# ==================================================
# 8. SCORE DISTRIBUTION SUMMARY
# ==================================================

print("\nCalculating score distributions...")

summary_records = []

for scenario in scenarios:

    score_column = f"LCI_{scenario}"

    summary_records.append({
        "scenario": scenario,
        "mean": df[score_column].mean(),
        "median": df[score_column].median(),
        "standard_deviation": df[score_column].std(),
        "minimum": df[score_column].min(),
        "maximum": df[score_column].max()
    })

summary_df = pd.DataFrame(summary_records)

# ==================================================
# 9. WITHIN-COHORT RANK CORRELATION
# ==================================================

print("\nComparing rankings against the 50:50 baseline...")

baseline_column = "LCI_A_BALANCED_50_50"

correlation_records = []

for scenario in scenarios:

    score_column = f"LCI_{scenario}"

    cohort_correlations = []

    for cohort, group in df.groupby("cohort_id"):

        if scenario == "A_BALANCED_50_50":

            rho = 1.0

        else:

            rho, _ = spearmanr(
                group[baseline_column],
                group[score_column]
            )

        if pd.notna(rho):
            cohort_correlations.append(rho)

    correlation_records.append({
        "scenario": scenario,
        "mean_cohort_spearman": np.mean(
            cohort_correlations
        ),
        "minimum_cohort_spearman": np.min(
            cohort_correlations
        ),
        "maximum_cohort_spearman": np.max(
            cohort_correlations
        ),
        "cohorts_analyzed": len(cohort_correlations)
    })

correlation_df = pd.DataFrame(correlation_records)

# ==================================================
# 10. TOP QUARTILE CLASSIFICATION
# ==================================================

print("\nCalculating top-quartile classification overlap...")

overlap_records = []

baseline_top = (
    df["PERCENTILE_A_BALANCED_50_50"] <= 0.25
)

for scenario in scenarios:

    percentile_column = f"PERCENTILE_{scenario}"

    scenario_top = (
        df[percentile_column] <= 0.25
    )

    cohort_overlaps = []

    for cohort, group in df.groupby("cohort_id"):

        baseline_group_top = (
            group["PERCENTILE_A_BALANCED_50_50"] <= 0.25
        )

        scenario_group_top = (
            group[percentile_column] <= 0.25
        )

        baseline_count = baseline_group_top.sum()

        if baseline_count == 0:
            continue

        common_count = (
            baseline_group_top & scenario_group_top
        ).sum()

        overlap_percentage = (
            common_count / baseline_count
        ) * 100

        cohort_overlaps.append(overlap_percentage)

    common_total = (
        baseline_top & scenario_top
    ).sum()

    total_baseline_top = baseline_top.sum()

    overall_overlap = (
        common_total / total_baseline_top * 100
        if total_baseline_top > 0 else np.nan
    )

    overlap_records.append({
        "scenario": scenario,
        "common_top_quartile_contexts": common_total,
        "baseline_top_quartile_contexts": total_baseline_top,
        "overall_top_quartile_overlap_percentage": (
            overall_overlap
        ),
        "mean_cohort_top_quartile_overlap": (
            np.mean(cohort_overlaps)
        ),
        "minimum_cohort_top_quartile_overlap": (
            np.min(cohort_overlaps)
        ),
        "cohorts_analyzed": len(cohort_overlaps)
    })

overlap_df = pd.DataFrame(overlap_records)

# ==================================================
# 11. SAVE OUTPUTS
# ==================================================

print("\nSaving sensitivity analysis outputs...")

df.to_csv(
    SCORE_OUTPUT,
    index=False
)

summary_df.to_csv(
    SUMMARY_OUTPUT,
    index=False
)

correlation_df.to_csv(
    RANKING_OUTPUT,
    index=False
)

overlap_df.to_csv(
    OVERLAP_OUTPUT,
    index=False
)

# ==================================================
# 12. DISPLAY RESULTS
# ==================================================

print("\n========== LCI SCORE DISTRIBUTION ==========")

print(
    summary_df.round(4).to_string(index=False)
)

print("\n========== WITHIN-COHORT RANK CORRELATION ==========")

print(
    correlation_df.round(4).to_string(index=False)
)

print("\n========== TOP QUARTILE OVERLAP ==========")

print(
    overlap_df.round(2).to_string(index=False)
)

# ==================================================
# 13. OUTPUT FILES
# ==================================================

print("\n========== GENERATED FILES ==========")

print("LCI scores:", SCORE_OUTPUT)
print("Score summary:", SUMMARY_OUTPUT)
print("Ranking sensitivity:", RANKING_OUTPUT)
print("Top quartile overlap:", OVERLAP_OUTPUT)

print("\n================================================")
print("LCI WEIGHT SENSITIVITY ANALYSIS COMPLETED.")
print("================================================")
