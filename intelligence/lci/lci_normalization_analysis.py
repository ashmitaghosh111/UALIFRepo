import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

FEATURE_FILE = PROCESSED_PATH / "lci_combined_features.csv"

PROFILE_FILE = PROCESSED_PATH / "learner_profile_base.csv"

OUTPUT_FILE = PROCESSED_PATH / "lci_normalization_comparison.csv"

DETAIL_FILE = PROCESSED_PATH / "lci_normalized_features.csv"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading LCI features and learner profile...")

features = pd.read_csv(FEATURE_FILE)

profile = pd.read_csv(PROFILE_FILE)

print("Feature dataset:", features.shape)
print("Profile dataset:", profile.shape)


# --------------------------------------------------
# 3. IDENTIFY COHORT IDENTIFIERS
# --------------------------------------------------

required_profile_columns = [
    "unified_learner_id",
    "code_module",
    "code_presentation"
]

for column in required_profile_columns:

    if column not in profile.columns:

        raise ValueError(
            f"Missing profile column: {column}"
        )


profile_columns = profile[
    required_profile_columns
].drop_duplicates(
    subset=["unified_learner_id"]
)

df = features.merge(
    profile_columns,
    on="unified_learner_id",
    how="left",
    validate="one_to_one"
)

if df[
    ["code_module", "code_presentation"]
].isna().any().any():

    raise ValueError(
        "Some learner contexts have missing cohort identifiers."
    )


# --------------------------------------------------
# 4. DEFINE PRIMARY VARIABILITY FEATURES
# --------------------------------------------------

primary_features = [
    "relative_score_std",
    "mean_absolute_change"
]

for column in primary_features:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# --------------------------------------------------
# 5. GLOBAL MIN-MAX NORMALIZATION
# --------------------------------------------------

print("\nApplying global min-max normalization...")

for column in primary_features:

    min_value = df[column].min()

    max_value = df[column].max()

    output_column = column + "_minmax"

    if max_value == min_value:

        df[output_column] = np.nan

    else:

        df[output_column] = (
            (df[column] - min_value)
            / (max_value - min_value)
        ) * 100


# --------------------------------------------------
# 6. GLOBAL PERCENTILE NORMALIZATION
# --------------------------------------------------

print("\nApplying global percentile normalization...")

for column in primary_features:

    output_column = column + "_global_percentile"

    df[output_column] = (
        df[column]
        .rank(pct=True) * 100
    )


# --------------------------------------------------
# 7. COHORT PERCENTILE NORMALIZATION
# --------------------------------------------------

print("\nApplying module-presentation percentile normalization...")

cohort_columns = [
    "code_module",
    "code_presentation"
]

for column in primary_features:

    output_column = column + "_cohort_percentile"

    df[output_column] = (
        df.groupby(cohort_columns)[column]
        .rank(pct=True) * 100
    )


# --------------------------------------------------
# 8. CONVERT VARIABILITY INTO STABILITY
# --------------------------------------------------

print("\nCalculating stability scores...")

normalization_columns = []

for column in primary_features:

    normalization_columns.extend([

        column + "_minmax",

        column + "_global_percentile",

        column + "_cohort_percentile"

    ])


for column in normalization_columns:

    stability_column = column.replace(
        "_minmax",
        "_stability"
    ).replace(
        "_global_percentile",
        "_stability"
    ).replace(
        "_cohort_percentile",
        "_stability"
    )

    df[stability_column] = 100 - df[column]


# --------------------------------------------------
# 9. GENERATE SUMMARY
# --------------------------------------------------

print("\nGenerating normalization summary...")

summary_rows = []

for column in normalization_columns:

    values = df[column].dropna()

    summary_rows.append({

        "normalization_method": column,

        "available_contexts": len(values),

        "mean": values.mean(),

        "median": values.median(),

        "std": values.std(),

        "minimum": values.min(),

        "maximum": values.max()

    })


summary = pd.DataFrame(summary_rows)

summary.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# 10. COHORT INFORMATION
# --------------------------------------------------

cohort_summary = (
    df.groupby(cohort_columns)
    .size()
    .reset_index(name="learner_contexts")
)

print("\nCohort distribution:")

print(cohort_summary.describe().round(2))

print("\nNumber of module-presentation cohorts:")

print(len(cohort_summary))


# --------------------------------------------------
# 11. DISPLAY RESULTS
# --------------------------------------------------

print("\n========== LCI NORMALIZATION COMPARISON ==========")

print(summary.round(3).to_string(index=False))


# --------------------------------------------------
# 12. SAVE DETAILED DATA
# --------------------------------------------------

df.to_csv(
    DETAIL_FILE,
    index=False
)

print("\nNormalization summary saved:")
print(OUTPUT_FILE)

print("\nDetailed normalized features saved:")
print(DETAIL_FILE)

print("\nLCI NORMALIZATION ANALYSIS COMPLETED SUCCESSFULLY.")
