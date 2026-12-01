import pandas as pd
import numpy as np
from pathlib import Path

# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

PROFILE_FILE = (
    PROCESSED_PATH / "learner_profile_base.csv"
)

RELATIVE_FILE = (
    PROCESSED_PATH / "lci_relative_consistency.csv"
)

VOLATILITY_FILE = (
    PROCESSED_PATH / "lci_date_level_volatility.csv"
)

NORMALIZED_FILE = (
    PROCESSED_PATH / "lci_corrected_normalized_features.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lci_learner_scores.csv"
)

SUMMARY_FILE = (
    PROCESSED_PATH / "lci_builder_summary.csv"
)

# ==================================================
# 2. DEFINE LCI WEIGHTS
# ==================================================

RELATIVE_WEIGHT = 0.50
TEMPORAL_WEIGHT = 0.50

print("\n======================================")
print("UNIFIED ADAPTIVE LEARNING INTELLIGENCE")
print("LEARNING CONSISTENCY INDEX BUILDER")
print("======================================")

print("\nSelected LCI weights:")
print("Relative Performance Stability:", RELATIVE_WEIGHT)
print("Temporal Performance Stability:", TEMPORAL_WEIGHT)

# ==================================================
# 3. LOAD DATASETS
# ==================================================

print("\nLoading datasets...")

profile = pd.read_csv(PROFILE_FILE)

relative = pd.read_csv(RELATIVE_FILE)

volatility = pd.read_csv(VOLATILITY_FILE)

normalized = pd.read_csv(NORMALIZED_FILE)

print("Learner profile:", profile.shape)
print("Relative consistency:", relative.shape)
print("Date-level volatility:", volatility.shape)
print("Normalized features:", normalized.shape)

# ==================================================
# 4. VALIDATE REQUIRED COLUMNS
# ==================================================

required_profile = [
    "unified_learner_id",
    "code_module",
    "code_presentation"
]

required_relative = [
    "unified_learner_id",
    "relative_score_std"
]

required_volatility = [
    "unified_learner_id",
    "mean_absolute_change"
]

required_normalized = [
    "unified_learner_id",
    "relative_variability_percentile",
    "temporal_volatility_percentile",
    "relative_performance_stability",
    "temporal_performance_stability"
]

datasets = [
    ("Profile", profile, required_profile),
    ("Relative", relative, required_relative),
    ("Volatility", volatility, required_volatility),
    ("Normalized", normalized, required_normalized)
]

for name, dataset, required in datasets:

    missing = [
        column for column in required
        if column not in dataset.columns
    ]

    if missing:
        raise ValueError(
            f"{name} dataset is missing columns: {missing}"
        )

# ==================================================
# 5. SELECT REQUIRED COLUMNS
# ==================================================

profile = profile[
    required_profile
].copy()

relative = relative[
    required_relative
].copy()

volatility = volatility[
    required_volatility
].copy()

normalized = normalized[
    required_normalized
].copy()

# ==================================================
# 6. CHECK DUPLICATE LEARNER IDENTIFIERS
# ==================================================

print("\nChecking learner identifiers...")

for name, dataset in [
    ("Profile", profile),
    ("Relative", relative),
    ("Volatility", volatility),
    ("Normalized", normalized)
]:

    duplicate_count = (
        dataset["unified_learner_id"].duplicated().sum()
    )

    print(f"{name} duplicates:", duplicate_count)

    if duplicate_count > 0:
        raise ValueError(
            f"Duplicate learner identifiers in {name}."
        )

# ==================================================
# 7. CREATE COMPLETE LEARNER BASE
# ==================================================

print("\nCreating complete learner base...")

df = profile.copy()

df = df.merge(
    relative,
    on="unified_learner_id",
    how="left",
    validate="one_to_one"
)

df = df.merge(
    volatility,
    on="unified_learner_id",
    how="left",
    validate="one_to_one"
)

# ==================================================
# 8. MERGE NORMALIZED FEATURES
# ==================================================

normalized_columns = [
    "unified_learner_id",
    "relative_variability_percentile",
    "temporal_volatility_percentile",
    "relative_performance_stability",
    "temporal_performance_stability"
]

df = df.merge(
    normalized[normalized_columns],
    on="unified_learner_id",
    how="left",
    validate="one_to_one"
)

print("Complete learner dataset:", df.shape)

# ==================================================
# 9. CONVERT NUMERIC FEATURES
# ==================================================

numeric_columns = [
    "relative_score_std",
    "mean_absolute_change",
    "relative_variability_percentile",
    "temporal_volatility_percentile",
    "relative_performance_stability",
    "temporal_performance_stability"
]

for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# ==================================================
# 10. VALIDATE COMPONENTS
# ==================================================

print("\nValidating LCI components...")

stability_columns = [
    "relative_performance_stability",
    "temporal_performance_stability"
]

for column in stability_columns:

    valid_values = df[column].dropna()

    if not valid_values.between(0, 100).all():
        raise ValueError(
            f"Invalid values detected in {column}."
        )

# ==================================================
# 11. DETERMINE EVIDENCE AVAILABILITY
# ==================================================

print("\nDetermining evidence availability...")

relative_available = (
    df["relative_performance_stability"].notna()
)

temporal_available = (
    df["temporal_performance_stability"].notna()
)

conditions = [
    relative_available & temporal_available,

    relative_available & ~temporal_available,

    ~relative_available & temporal_available
]

statuses = [
    "BOTH_COMPONENTS_AVAILABLE",

    "RELATIVE_COMPONENT_ONLY",

    "TEMPORAL_COMPONENT_ONLY"
]

df["lci_evidence_status"] = np.select(
    conditions,
    statuses,
    default="INSUFFICIENT_EVIDENCE"
)

# ==================================================
# 12. CALCULATE COMPONENT CONTRIBUTIONS
# ==================================================

print("\nCalculating component contributions...")

df["relative_component_contribution"] = (
    df["relative_performance_stability"]
    * RELATIVE_WEIGHT
)

df["temporal_component_contribution"] = (
    df["temporal_performance_stability"]
    * TEMPORAL_WEIGHT
)

# ==================================================
# 13. CALCULATE FINAL LCI
# ==================================================

print("\nCalculating Learning Consistency Index...")

eligible = (
    df["lci_evidence_status"]
    == "BOTH_COMPONENTS_AVAILABLE"
)

df["LCI_score"] = np.nan

df.loc[eligible, "LCI_score"] = (
    df.loc[
        eligible,
        "relative_component_contribution"
    ]
    +
    df.loc[
        eligible,
        "temporal_component_contribution"
    ]
)

# ==================================================
# 14. VALIDATE FINAL LCI SCORES
# ==================================================

valid_scores = df["LCI_score"].dropna()

if not valid_scores.between(0, 100).all():
    raise ValueError(
        "LCI score outside the expected 0-100 range."
    )

print("Valid LCI scores:", len(valid_scores))

# ==================================================
# 15. CREATE LCI EVIDENCE DESCRIPTION
# ==================================================

evidence_descriptions = {
    "BOTH_COMPONENTS_AVAILABLE":
        "Both relative and temporal stability evidence available.",

    "RELATIVE_COMPONENT_ONLY":
        "Relative stability evidence available; temporal evidence insufficient.",

    "TEMPORAL_COMPONENT_ONLY":
        "Temporal stability evidence available; relative evidence insufficient.",

    "INSUFFICIENT_EVIDENCE":
        "Insufficient evidence to calculate LCI."
}

df["lci_evidence_description"] = (
    df["lci_evidence_status"]
    .map(evidence_descriptions)
)

# ==================================================
# 16. CREATE SUMMARY
# ==================================================

summary_records = []

summary_records.append({
    "metric": "Total learner contexts",
    "value": len(df)
})

summary_records.append({
    "metric": "Eligible learner contexts",
    "value": int(eligible.sum())
})

summary_records.append({
    "metric": "Unscored learner contexts",
    "value": int((~eligible).sum())
})

summary_records.append({
    "metric": "Mean LCI score",
    "value": valid_scores.mean()
})

summary_records.append({
    "metric": "Median LCI score",
    "value": valid_scores.median()
})

summary_records.append({
    "metric": "LCI standard deviation",
    "value": valid_scores.std()
})

summary_records.append({
    "metric": "Minimum LCI score",
    "value": valid_scores.min()
})

summary_records.append({
    "metric": "Maximum LCI score",
    "value": valid_scores.max()
})

summary_df = pd.DataFrame(summary_records)

# ==================================================
# 17. SAVE OUTPUTS
# ==================================================

print("\nSaving LCI outputs...")

df.to_csv(
    OUTPUT_FILE,
    index=False
)

summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)

# ==================================================
# 18. DISPLAY RESULTS
# ==================================================

print("\n========== LCI EVIDENCE STATUS ==========")

print(
    df["lci_evidence_status"]
    .value_counts()
    .to_string()
)

print("\n========== LCI SCORE SUMMARY ==========")

print(
    summary_df.to_string(index=False)
)

print("\n========== LCI SCORE DISTRIBUTION ==========")

print(
    df["LCI_score"].describe().round(3)
)

# ==================================================
# 19. FINAL OUTPUT
# ==================================================

print("\nGenerated files:")
print(OUTPUT_FILE)
print(SUMMARY_FILE)

print("\n======================================")
print("LCI BUILDER COMPLETED SUCCESSFULLY.")
print("======================================")