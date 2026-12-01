import pandas as pd
import numpy as np
from pathlib import Path

# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

RELATIVE_FILE = (
    PROCESSED_PATH / "lci_relative_consistency.csv"
)

VOLATILITY_FILE = (
    PROCESSED_PATH / "lci_date_level_volatility.csv"
)

PROFILE_FILE = (
    PROCESSED_PATH / "learner_profile_base.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lci_corrected_normalized_features.csv"
)

SUMMARY_FILE = (
    PROCESSED_PATH / "lci_corrected_normalization_summary.csv"
)

# ==================================================
# 2. LOAD DATASETS
# ==================================================

print("\nLoading LCI datasets...")

relative = pd.read_csv(RELATIVE_FILE)
volatility = pd.read_csv(VOLATILITY_FILE)
profile = pd.read_csv(PROFILE_FILE)

print("Relative consistency:", relative.shape)
print("Date-level volatility:", volatility.shape)
print("Learner profile:", profile.shape)

# ==================================================
# 3. SELECT REQUIRED COLUMNS
# ==================================================

relative = relative[
    [
        "unified_learner_id",
        "relative_score_std"
    ]
].copy()

volatility = volatility[
    [
        "unified_learner_id",
        "mean_absolute_change"
    ]
].copy()

profile = profile[
    [
        "unified_learner_id",
        "code_module",
        "code_presentation"
    ]
].copy()

# ==================================================
# 4. VALIDATE LEARNER IDENTIFIERS
# ==================================================

for name, dataset in [
    ("Relative", relative),
    ("Volatility", volatility),
    ("Profile", profile)
]:

    duplicate_count = (
        dataset["unified_learner_id"].duplicated().sum()
    )

    if duplicate_count > 0:
        raise ValueError(
            f"Duplicate learner IDs found in {name} dataset."
        )

# ==================================================
# 5. MERGE SELECTED FEATURES
# ==================================================

print("\nMerging selected LCI features...")

df = relative.merge(
    volatility,
    on="unified_learner_id",
    how="inner",
    validate="one_to_one"
)

df = df.merge(
    profile,
    on="unified_learner_id",
    how="inner",
    validate="one_to_one"
)

print("Merged dataset:", df.shape)

# ==================================================
# 6. VALIDATE FEATURE AVAILABILITY
# ==================================================

features = [
    "relative_score_std",
    "mean_absolute_change"
]

for feature in features:

    df[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )

    print(
        feature,
        "available:",
        df[feature].notna().sum(),
        "missing:",
        df[feature].isna().sum()
    )

# ==================================================
# 7. COHORT IDENTIFICATION
# ==================================================

df["cohort_id"] = (
    df["code_module"].astype(str)
    + "_"
    + df["code_presentation"].astype(str)
)

print("\nNumber of cohorts:", df["cohort_id"].nunique())

print("\nCohort sizes:")
print(
    df.groupby("cohort_id").size().describe()
)

# ==================================================
# 8. COHORT PERCENTILE NORMALIZATION
# ==================================================

print("\nCalculating cohort percentile ranks...")

def calculate_percentile(series):

    valid = series.notna()

    result = pd.Series(
        np.nan,
        index=series.index,
        dtype=float
    )

    if valid.sum() == 1:
        result.loc[valid] = 50.0

    elif valid.sum() > 1:
        result.loc[valid] = (
            series.loc[valid]
            .rank(method="average", pct=True)
            * 100
        )

    return result


df["relative_variability_percentile"] = (
    df.groupby("cohort_id")["relative_score_std"]
    .transform(calculate_percentile)
)

df["temporal_volatility_percentile"] = (
    df.groupby("cohort_id")["mean_absolute_change"]
    .transform(calculate_percentile)
)

# ==================================================
# 9. REVERSE PERCENTILES TO REPRESENT STABILITY
# ==================================================

df["relative_performance_stability"] = (
    100 - df["relative_variability_percentile"]
)

df["temporal_performance_stability"] = (
    100 - df["temporal_volatility_percentile"]
)

# ==================================================
# 10. EVIDENCE AVAILABILITY
# ==================================================

df["lci_evidence_status"] = np.select(
    [
        df["relative_performance_stability"].notna()
        & df["temporal_performance_stability"].notna(),

        df["relative_performance_stability"].notna()
        | df["temporal_performance_stability"].notna()
    ],
    [
        "BOTH_COMPONENTS_AVAILABLE",
        "PARTIAL_COMPONENT_EVIDENCE"
    ],
    default="INSUFFICIENT_EVIDENCE"
)

# ==================================================
# 11. NORMALIZATION SUMMARY
# ==================================================

summary_records = []

summary_features = [
    "relative_variability_percentile",
    "temporal_volatility_percentile",
    "relative_performance_stability",
    "temporal_performance_stability"
]

for feature in summary_features:

    summary_records.append({
        "feature": feature,
        "available_count": df[feature].notna().sum(),
        "mean": df[feature].mean(),
        "median": df[feature].median(),
        "standard_deviation": df[feature].std(),
        "minimum": df[feature].min(),
        "maximum": df[feature].max()
    })

summary_df = pd.DataFrame(summary_records)

# ==================================================
# 12. COHORT-LEVEL VALIDATION
# ==================================================

cohort_summary = (
    df.groupby("cohort_id")
    .agg(
        learner_contexts=(
            "unified_learner_id", "count"
        ),
        relative_feature_available=(
            "relative_performance_stability",
            "count"
        ),
        temporal_feature_available=(
            "temporal_performance_stability",
            "count"
        )
    )
    .reset_index()
)

# ==================================================
# 13. SAVE OUTPUTS
# ==================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)

summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)

cohort_summary.to_csv(
    PROCESSED_PATH / "lci_corrected_cohort_summary.csv",
    index=False
)

# ==================================================
# 14. DISPLAY RESULTS
# ==================================================

print("\n========== LCI NORMALIZATION SUMMARY ==========")

print(summary_df.round(3).to_string(index=False))

print("\n========== EVIDENCE STATUS ==========")

print(
    df["lci_evidence_status"]
    .value_counts(dropna=False)
    .to_string()
)

print("\n========== COHORT SUMMARY ==========")

print(cohort_summary.to_string(index=False))

print("\nOutput files generated:")
print(OUTPUT_FILE)
print(SUMMARY_FILE)
print(
    PROCESSED_PATH / "lci_corrected_cohort_summary.csv"
)

print("\nLCI CORRECTED NORMALIZATION COMPLETED.")
