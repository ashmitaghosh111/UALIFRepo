import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import pearsonr, spearmanr

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH /
    "unified_learner_intelligence.csv"
)

# --------------------------------------------------
# 2. LOAD INTEGRATED DATASET
# --------------------------------------------------

print("\nLoading unified learner intelligence dataset...")

df = pd.read_csv(INPUT_FILE)

print("Dataset shape:", df.shape)

# Four analytical dimensions
index_columns = [
    "LPI_score",
    "LPrI_score",
    "LEI_score",
    "LCI_score"
]

# Validate required columns
for column in index_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

# Convert scores to numeric
for column in index_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# --------------------------------------------------
# 3. INDEX DESCRIPTIVE STATISTICS
# --------------------------------------------------

print("\nCalculating index descriptive statistics...")

descriptive_summary = df[index_columns].describe().T

descriptive_summary["available_records"] = (
    df[index_columns].notna().sum()
)

descriptive_summary["missing_records"] = (
    df[index_columns].isna().sum()
)

descriptive_summary["coverage_percentage"] = (
    df[index_columns].notna().mean() * 100
)

descriptive_summary.to_csv(
    PROCESSED_PATH /
    "cross_index_descriptive_summary.csv"
)

print(descriptive_summary.to_string())


# --------------------------------------------------
# 4. PAIRWISE CORRELATION ANALYSIS
# --------------------------------------------------

print("\nCalculating pairwise correlations...")

correlation_results = []

for i in range(len(index_columns)):

    for j in range(i + 1, len(index_columns)):

        index_a = index_columns[i]
        index_b = index_columns[j]

        pair = df[[index_a, index_b]].dropna()

        n = len(pair)

        if n < 3:
            continue

        pearson_result = pearsonr(
            pair[index_a],
            pair[index_b]
        )

        spearman_result = spearmanr(
            pair[index_a],
            pair[index_b]
        )

        correlation_results.append({

            "index_1": index_a,
            "index_2": index_b,
            "sample_size": n,

            "pearson_correlation":
                pearson_result.statistic,

            "pearson_p_value":
                pearson_result.pvalue,

            "spearman_correlation":
                spearman_result.statistic,

            "spearman_p_value":
                spearman_result.pvalue

        })


correlation_df = pd.DataFrame(
    correlation_results
)

correlation_df.to_csv(
    PROCESSED_PATH /
    "cross_index_correlations.csv",
    index=False
)

print("\nPairwise correlation results:")
print(correlation_df.to_string(index=False))


# --------------------------------------------------
# 5. PAIRWISE EVIDENCE COVERAGE
# --------------------------------------------------

print("\nCalculating pairwise evidence coverage...")

coverage_results = []

for i in range(len(index_columns)):

    for j in range(i + 1, len(index_columns)):

        index_a = index_columns[i]
        index_b = index_columns[j]

        available = (
            df[index_a].notna()
            & df[index_b].notna()
        )

        count = available.sum()

        coverage_results.append({

            "index_1": index_a,
            "index_2": index_b,

            "available_contexts": count,

            "coverage_percentage":
                round(count / len(df) * 100, 2)

        })


coverage_df = pd.DataFrame(coverage_results)

coverage_df.to_csv(
    PROCESSED_PATH /
    "cross_index_pairwise_coverage.csv",
    index=False
)

print("\nPairwise coverage:")
print(coverage_df.to_string(index=False))


# --------------------------------------------------
# 6. COMPLETE INDEX COMBINATION DISTRIBUTION
# --------------------------------------------------

print("\nAnalysing index availability combinations...")

df["index_combination"] = df[index_columns].notna().apply(
    lambda row: " + ".join(
        [
            index_columns[i].replace("_score", "")
            for i, available in enumerate(row)
            if available
        ]
    ) if row.any() else "NO_INDEX_AVAILABLE",
    axis=1
)

combination_summary = (
    df["index_combination"]
    .value_counts()
    .rename_axis("available_indices")
    .reset_index(name="learner_context_count")
)

combination_summary["percentage"] = (
    combination_summary["learner_context_count"]
    / len(df) * 100
).round(2)

combination_summary.to_csv(
    PROCESSED_PATH /
    "cross_index_combination_summary.csv",
    index=False
)

print("\nIndex combination distribution:")
print(combination_summary.to_string(index=False))


# --------------------------------------------------
# 7. CONTRASTING LEARNER PATTERNS
# --------------------------------------------------

print("\nIdentifying contrasting learner patterns...")

pattern_df = df[
    [
        "unified_learner_id",
        "code_module",
        "code_presentation"
    ] + index_columns
].copy()

# Calculate thresholds using available scores
lei_high_threshold = pattern_df[
    "LEI_score"
].quantile(0.75)

lei_low_threshold = pattern_df[
    "LEI_score"
].quantile(0.25)

lpi_high_threshold = pattern_df[
    "LPI_score"
].quantile(0.75)

lpi_low_threshold = pattern_df[
    "LPI_score"
].quantile(0.25)


def classify_engagement_performance(row):

    lei = row["LEI_score"]
    lpi = row["LPI_score"]

    if pd.isna(lei) or pd.isna(lpi):
        return "INSUFFICIENT_EVIDENCE"

    if lei >= lei_high_threshold and lpi <= lpi_low_threshold:
        return "HIGH_ENGAGEMENT_LOW_PERFORMANCE"

    if lei <= lei_low_threshold and lpi >= lpi_high_threshold:
        return "LOW_ENGAGEMENT_HIGH_PERFORMANCE"

    if lei >= lei_high_threshold and lpi >= lpi_high_threshold:
        return "HIGH_ENGAGEMENT_HIGH_PERFORMANCE"

    if lei <= lei_low_threshold and lpi <= lpi_low_threshold:
        return "LOW_ENGAGEMENT_LOW_PERFORMANCE"

    return "MIXED_OR_INTERMEDIATE_PATTERN"


pattern_df["engagement_performance_pattern"] = (
    pattern_df.apply(
        classify_engagement_performance,
        axis=1
    )
)


pattern_summary = (
    pattern_df["engagement_performance_pattern"]
    .value_counts()
    .rename_axis("learner_pattern")
    .reset_index(name="learner_context_count")
)

pattern_summary["percentage"] = (
    pattern_summary["learner_context_count"]
    / len(pattern_df) * 100
).round(2)

pattern_df.to_csv(
    PROCESSED_PATH /
    "cross_index_learner_patterns.csv",
    index=False
)

pattern_summary.to_csv(
    PROCESSED_PATH /
    "cross_index_pattern_summary.csv",
    index=False
)

print("\nEngagement-performance patterns:")
print(pattern_summary.to_string(index=False))

print("\nThresholds used:")
print("High LEI:", round(lei_high_threshold, 2))
print("Low LEI:", round(lei_low_threshold, 2))
print("High LPI:", round(lpi_high_threshold, 2))
print("Low LPI:", round(lpi_low_threshold, 2))


# --------------------------------------------------
# 8. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 70)
print("UALIF CROSS-INDEX RELATIONSHIP ANALYSIS COMPLETED")
print("=" * 70)

print("\nTotal learner-course contexts:", len(df))

print(
    "Contexts with all four indices:",
    df[index_columns].notna().all(axis=1).sum()
)

print(
    "Contexts with at least two indices:",
    (df[index_columns].notna().sum(axis=1) >= 2).sum()
)

print("\nGenerated output files:")

output_files = [
    "cross_index_descriptive_summary.csv",
    "cross_index_correlations.csv",
    "cross_index_pairwise_coverage.csv",
    "cross_index_combination_summary.csv",
    "cross_index_learner_patterns.csv",
    "cross_index_pattern_summary.csv"
]

for filename in output_files:
    print(PROCESSED_PATH / filename)

print("\nCross-index analysis completed successfully.")
