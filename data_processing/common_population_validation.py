import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import pearsonr, spearmanr


# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "unified_learner_intelligence.csv"

OUTPUT_PATH = PROCESSED_PATH


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading unified learner intelligence dataset...")

df = pd.read_csv(INPUT_FILE)

print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. DEFINE INDEX COLUMNS
# --------------------------------------------------

index_columns = [
    "LPI_score",
    "LPrI_score",
    "LEI_score",
    "LCI_score"
]

required_columns = index_columns + [
    "code_module",
    "code_presentation"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )


# --------------------------------------------------
# 4. CREATE COMMON POPULATION
# --------------------------------------------------

print("\nIdentifying common learner population...")

common_df = df.dropna(
    subset=index_columns
).copy()

print("Original learner contexts:", len(df))

print(
    "Contexts with all four indices:",
    len(common_df)
)

print(
    "Common population coverage:",
    round(len(common_df) / len(df) * 100, 2),
    "%"
)

# Verify that all four index values are available.

assert common_df[index_columns].notna().all().all()


# --------------------------------------------------
# 5. COMMON-POPULATION CORRELATION ANALYSIS
# --------------------------------------------------

print("\nCalculating common-population correlations...")

pearson_matrix = common_df[index_columns].corr(
    method="pearson"
)

spearman_matrix = common_df[index_columns].corr(
    method="spearman"
)

print("\nPearson Correlation Matrix:")
print(pearson_matrix.round(4))

print("\nSpearman Correlation Matrix:")
print(spearman_matrix.round(4))


pearson_matrix.to_csv(
    OUTPUT_PATH / "common_population_pearson_matrix.csv"
)

spearman_matrix.to_csv(
    OUTPUT_PATH / "common_population_spearman_matrix.csv"
)


# --------------------------------------------------
# 6. PAIRWISE CORRELATION DETAILS
# --------------------------------------------------

print("\nGenerating detailed correlation results...")

index_pairs = [
    ("LPI_score", "LPrI_score"),
    ("LPI_score", "LEI_score"),
    ("LPI_score", "LCI_score"),
    ("LPrI_score", "LEI_score"),
    ("LPrI_score", "LCI_score"),
    ("LEI_score", "LCI_score")
]

correlation_results = []

for col1, col2 in index_pairs:

    x = common_df[col1]
    y = common_df[col2]

    pearson_result = pearsonr(x, y)

    spearman_result = spearmanr(x, y)

    correlation_results.append({

        "index_1": col1,
        "index_2": col2,

        "sample_size": len(common_df),

        "pearson_correlation": pearson_result.statistic,
        "pearson_p_value": pearson_result.pvalue,

        "spearman_correlation": spearman_result.statistic,
        "spearman_p_value": spearman_result.pvalue

    })


correlation_details = pd.DataFrame(
    correlation_results
)

correlation_details.to_csv(
    OUTPUT_PATH / "common_population_correlation_details.csv",
    index=False
)

print("\nCommon-Population Correlation Details:")
print(correlation_details.round(4).to_string(index=False))


# --------------------------------------------------
# 7. MODULE-PRESENTATION LEVEL ANALYSIS
# --------------------------------------------------

print("\nAnalysing module-presentation cohorts...")

cohort_results = []

for (module, presentation), group in common_df.groupby(
    ["code_module", "code_presentation"]
):

    if len(group) < 30:
        continue

    for col1, col2 in index_pairs:

        spearman_result = spearmanr(
            group[col1],
            group[col2]
        )

        cohort_results.append({

            "code_module": module,
            "code_presentation": presentation,

            "index_1": col1,
            "index_2": col2,

            "sample_size": len(group),

            "spearman_correlation": spearman_result.statistic,
            "spearman_p_value": spearman_result.pvalue

        })


cohort_correlation_df = pd.DataFrame(
    cohort_results
)

cohort_correlation_df.to_csv(
    OUTPUT_PATH / "cohort_level_cross_index_correlations.csv",
    index=False
)

print("\nNumber of module-presentation cohorts analysed:",
      cohort_correlation_df[
          ["code_module", "code_presentation"]
      ].drop_duplicates().shape[0])


# --------------------------------------------------
# 8. SUMMARISE COHORT RELATIONSHIPS
# --------------------------------------------------

cohort_summary = (
    cohort_correlation_df
    .groupby(["index_1", "index_2"])
    ["spearman_correlation"]
    .agg([
        "count",
        "mean",
        "median",
        "std",
        "min",
        "max"
    ])
    .reset_index()
)

cohort_summary.to_csv(
    OUTPUT_PATH / "cohort_correlation_summary.csv",
    index=False
)

print("\nCohort Correlation Summary:")
print(cohort_summary.round(4).to_string(index=False))


# --------------------------------------------------
# 9. GENERATE CORRELATION HEATMAP
# --------------------------------------------------

print("\nGenerating correlation heatmap...")

fig, ax = plt.subplots(figsize=(9, 7))

image = ax.imshow(
    spearman_matrix.values,
    aspect="auto"
)

ax.set_xticks(range(len(index_columns)))
ax.set_yticks(range(len(index_columns)))

ax.set_xticklabels(index_columns, rotation=30, ha="right")
ax.set_yticklabels(index_columns)

for i in range(len(index_columns)):
    for j in range(len(index_columns)):

        ax.text(
            j,
            i,
            f"{spearman_matrix.iloc[i, j]:.3f}",
            ha="center",
            va="center"
        )

ax.set_title(
    "UALIF Common-Population Spearman Correlation"
)

fig.colorbar(image, ax=ax, label="Spearman Correlation")

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "common_population_correlation_heatmap.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

summary = pd.DataFrame({

    "metric": [
        "Total learner contexts",
        "Common population contexts",
        "Common population coverage percentage",
        "Number of module-presentation cohorts",
        "Number of index pairs analysed"
    ],

    "value": [
        len(df),
        len(common_df),
        round(len(common_df) / len(df) * 100, 2),
        cohort_correlation_df[
            ["code_module", "code_presentation"]
        ].drop_duplicates().shape[0],
        len(index_pairs)
    ]

})

summary.to_csv(
    OUTPUT_PATH / "common_population_validation_summary.csv",
    index=False
)


print("\n======================================")
print("COMMON-POPULATION VALIDATION COMPLETED")
print("======================================")

print("\nGenerated files:")

print("1. common_population_pearson_matrix.csv")
print("2. common_population_spearman_matrix.csv")
print("3. common_population_correlation_details.csv")
print("4. cohort_level_cross_index_correlations.csv")
print("5. cohort_correlation_summary.csv")
print("6. common_population_correlation_heatmap.png")
print("7. common_population_validation_summary.csv")

print("\nAll outputs saved in:")
print(OUTPUT_PATH)