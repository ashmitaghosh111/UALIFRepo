import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr

# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

RELATIVE_FILE = PROCESSED_PATH / "lci_relative_consistency.csv"
VOLATILITY_FILE = PROCESSED_PATH / "lci_date_level_volatility.csv"
DIRECTION_FILE = PROCESSED_PATH / "lci_date_level_directional.csv"

OUTPUT_FILE = PROCESSED_PATH / "lci_corrected_feature_relationships.csv"
CORRELATION_FILE = PROCESSED_PATH / "lci_corrected_correlation_matrix.csv"
SAMPLE_FILE = PROCESSED_PATH / "lci_corrected_pairwise_sample_sizes.csv"
AVAILABILITY_FILE = PROCESSED_PATH / "lci_corrected_feature_availability.csv"

# ==================================================
# 2. LOAD DATASETS
# ==================================================

print("\nLoading corrected LCI feature datasets...")

relative = pd.read_csv(RELATIVE_FILE)
volatility = pd.read_csv(VOLATILITY_FILE)
direction = pd.read_csv(DIRECTION_FILE)

print("\nDataset dimensions:")
print("Relative consistency:", relative.shape)
print("Date-level volatility:", volatility.shape)
print("Date-level direction:", direction.shape)

# ==================================================
# 3. REMOVE DUPLICATE COLUMN NAMES
# ==================================================

print("\nChecking duplicate column names...")

relative = relative.loc[:, ~relative.columns.duplicated()].copy()
volatility = volatility.loc[:, ~volatility.columns.duplicated()].copy()
direction = direction.loc[:, ~direction.columns.duplicated()].copy()

print("Duplicate column names removed where present.")

# ==================================================
# 4. VALIDATE REQUIRED COLUMNS
# ==================================================

required_relative = [
    "unified_learner_id",
    "relative_score_std"
]

required_volatility = [
    "unified_learner_id",
    "mean_absolute_change",
    "change_std"
]

required_direction = [
    "unified_learner_id",
    "directional_consistency_percentage"
]

datasets = [
    ("Relative", relative, required_relative),
    ("Volatility", volatility, required_volatility),
    ("Direction", direction, required_direction)
]

for name, dataset, required in datasets:

    missing = [
        col for col in required
        if col not in dataset.columns
    ]

    if missing:
        raise ValueError(
            f"{name} dataset is missing columns: {missing}"
        )

# ==================================================
# 5. SELECT REQUIRED FEATURES
# ==================================================

relative = relative[required_relative].copy()
volatility = volatility[required_volatility].copy()
direction = direction[required_direction].copy()

# ==================================================
# 6. CHECK LEARNER ID UNIQUENESS
# ==================================================

print("\nChecking learner-context uniqueness...")

for name, dataset in [
    ("Relative", relative),
    ("Volatility", volatility),
    ("Direction", direction)
]:

    duplicate_count = dataset[
        "unified_learner_id"
    ].duplicated().sum()

    print(f"{name} duplicate learner IDs:", duplicate_count)

    if duplicate_count > 0:
        raise ValueError(
            f"Duplicate learner IDs found in {name} dataset."
        )

# ==================================================
# 7. MERGE DATASETS
# ==================================================

print("\nMerging corrected LCI features...")

df = relative.merge(
    volatility,
    on="unified_learner_id",
    how="outer",
    validate="one_to_one"
)

df = df.merge(
    direction,
    on="unified_learner_id",
    how="outer",
    validate="one_to_one"
)

df = df.loc[:, ~df.columns.duplicated()].copy()

if not df.columns.is_unique:
    raise ValueError("Duplicate columns detected after merging.")

print("\nMerged dataset dimensions:", df.shape)
print("Merged columns:", df.columns.tolist())

# ==================================================
# 8. DEFINE ANALYTICAL FEATURES
# ==================================================

features = [
    "relative_score_std",
    "mean_absolute_change",
    "change_std",
    "directional_consistency_percentage"
]

for col in features:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# ==================================================
# 9. FEATURE AVAILABILITY
# ==================================================

print("\n========== FEATURE AVAILABILITY ==========")

availability_records = []

for col in features:

    available = int(df[col].notna().sum())
    missing = int(df[col].isna().sum())

    percentage = (
        available / len(df) * 100
        if len(df) > 0 else 0
    )

    availability_records.append({
        "feature": col,
        "available_contexts": available,
        "missing_contexts": missing,
        "availability_percentage": round(percentage, 2)
    })

    print(
        f"{col}: {available} available, "
        f"{missing} missing ({percentage:.2f}%)"
    )

availability_df = pd.DataFrame(availability_records)

# ==================================================
# 10. SPEARMAN CORRELATION ANALYSIS
# ==================================================

print("\nCalculating pairwise Spearman correlations...")

correlation_matrix = pd.DataFrame(
    np.nan,
    index=features,
    columns=features
)

sample_records = []
relationship_records = []

# Extract each feature as a Series before analysis.
# This prevents duplicate-column selection ambiguity.

for i, feature1 in enumerate(features):

    series1_all = df[feature1]

    for j, feature2 in enumerate(features):

        series2_all = df[feature2]

        # Handle diagonal correlations separately.
        if i == j:

            n = int(series1_all.notna().sum())

            rho = 1.0 if n > 0 else np.nan
            p_value = 0.0 if n > 0 else np.nan

        else:

            pair = pd.concat(
                [
                    series1_all.rename("x"),
                    series2_all.rename("y")
                ],
                axis=1
            ).dropna()

            n = len(pair)

            x = pair["x"]
            y = pair["y"]

            if (
                n >= 3
                and x.nunique() > 1
                and y.nunique() > 1
            ):

                rho, p_value = spearmanr(x, y)

            else:

                rho = np.nan
                p_value = np.nan

        correlation_matrix.loc[
            feature1, feature2
        ] = rho

        sample_records.append({
            "feature_1": feature1,
            "feature_2": feature2,
            "sample_size": n
        })

        # Store each unique pair once.
        if i < j:

            relationship_records.append({
                "feature_1": feature1,
                "feature_2": feature2,
                "sample_size": n,
                "spearman_correlation": rho,
                "p_value": p_value
            })

# ==================================================
# 11. SAVE ANALYTICAL OUTPUTS
# ==================================================

print("\nSaving analytical outputs...")

correlation_matrix.to_csv(CORRELATION_FILE)

sample_df = pd.DataFrame(sample_records)

sample_df.to_csv(
    SAMPLE_FILE,
    index=False
)

relationship_df = pd.DataFrame(relationship_records)

relationship_df.to_csv(
    OUTPUT_FILE,
    index=False
)

availability_df.to_csv(
    AVAILABILITY_FILE,
    index=False
)

# ==================================================
# 12. DISPLAY CORRELATION MATRIX
# ==================================================

print("\n========== CORRECTED LCI CORRELATION MATRIX ==========")

print(correlation_matrix.round(3).to_string())

# ==================================================
# 13. DISPLAY PAIRWISE RELATIONSHIPS
# ==================================================

print("\n========== PAIRWISE FEATURE RELATIONSHIPS ==========")

print(
    relationship_df.round(4).to_string(index=False)
)

# ==================================================
# 14. DISPLAY PAIRWISE SAMPLE SIZES
# ==================================================

print("\n========== PAIRWISE SAMPLE SIZES ==========")

print(
    sample_df.to_string(index=False)
)

# ==================================================
# 15. DISPLAY FEATURE AVAILABILITY
# ==================================================

print("\n========== FEATURE AVAILABILITY SUMMARY ==========")

print(
    availability_df.to_string(index=False)
)

# ==================================================
# 16. SAVE COMPLETION
# ==================================================

print("\n========== OUTPUT FILES ==========")

print("Relationship analysis:", OUTPUT_FILE)
print("Correlation matrix:", CORRELATION_FILE)
print("Pairwise sample sizes:", SAMPLE_FILE)
print("Feature availability:", AVAILABILITY_FILE)

print("\n==================================================")
print("CORRECTED LCI FEATURE RELATIONSHIP ANALYSIS COMPLETED SUCCESSFULLY.")
print("==================================================")
