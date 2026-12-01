import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

RAW_FILE = PROCESSED_PATH / "lci_feature_analysis.csv"

RELATIVE_FILE = PROCESSED_PATH / "lci_relative_consistency.csv"

VOLATILITY_FILE = PROCESSED_PATH / "lci_volatility_analysis.csv"

DIRECTION_FILE = PROCESSED_PATH / "lci_directional_consistency.csv"

OUTPUT_FILE = PROCESSED_PATH / "lci_feature_relationships.csv"

SUMMARY_FILE = PROCESSED_PATH / "lci_feature_relationship_summary.csv"


# --------------------------------------------------
# 2. LOAD DATASETS
# --------------------------------------------------

print("Loading LCI feature datasets...")

raw = pd.read_csv(RAW_FILE)

relative = pd.read_csv(RELATIVE_FILE)

volatility = pd.read_csv(VOLATILITY_FILE)

direction = pd.read_csv(DIRECTION_FILE)

print("Raw dataset:", raw.shape)

print("Relative dataset:", relative.shape)

print("Volatility dataset:", volatility.shape)

print("Direction dataset:", direction.shape)


# --------------------------------------------------
# 3. SELECT REQUIRED FEATURES
# --------------------------------------------------

raw_features = raw[
    ["unified_learner_id", "score_std"]
].copy()

relative_features = relative[
    ["unified_learner_id", "relative_score_std"]
].copy()

volatility_features = volatility[
    [
        "unified_learner_id",
        "mean_absolute_change",
        "change_std"
    ]
].copy()

direction_features = direction[
    [
        "unified_learner_id",
        "directional_consistency_percentage"
    ]
].copy()


# --------------------------------------------------
# 4. MERGE LEARNER CONTEXTS
# --------------------------------------------------

print("\nMerging LCI features...")

df = raw_features.merge(
    relative_features,
    on="unified_learner_id",
    how="outer",
    validate="one_to_one"
)

df = df.merge(
    volatility_features,
    on="unified_learner_id",
    how="outer",
    validate="one_to_one"
)

df = df.merge(
    direction_features,
    on="unified_learner_id",
    how="outer",
    validate="one_to_one"
)

print("Merged dataset:", df.shape)

feature_columns = [
    "score_std",
    "relative_score_std",
    "mean_absolute_change",
    "change_std",
    "directional_consistency_percentage"
]

df[feature_columns] = df[
    feature_columns
].apply(pd.to_numeric, errors="coerce")


# --------------------------------------------------
# 5. FEATURE AVAILABILITY
# --------------------------------------------------

print("\nFeature availability:")

for column in feature_columns:

    available = df[column].notna().sum()

    missing = df[column].isna().sum()

    print(
        f"{column}: Available={available}, Missing={missing}"
    )


# --------------------------------------------------
# 6. SPEARMAN CORRELATION
# --------------------------------------------------

print("\nCalculating Spearman correlations...")

correlation = df[
    feature_columns
].corr(method="spearman")

print("\n========== SPEARMAN CORRELATION MATRIX ==========")

print(correlation.round(3))

correlation.to_csv(OUTPUT_FILE)


# --------------------------------------------------
# 7. PAIRWISE SAMPLE SIZES
# --------------------------------------------------

print("\nCalculating pairwise observation counts...")

pairwise_counts = df[
    feature_columns
].notna().astype(int).T.dot(
    df[feature_columns].notna().astype(int)
)

print("\nPairwise sample sizes:")

print(pairwise_counts)

pairwise_counts.to_csv(
    PROCESSED_PATH / "lci_pairwise_sample_sizes.csv"
)


# --------------------------------------------------
# 8. FEATURE SUMMARY
# --------------------------------------------------

print("\nGenerating feature summary...")

summary = df[feature_columns].describe().T

summary["available_records"] = df[
    feature_columns
].count()

summary["missing_records"] = df[
    feature_columns
].isna().sum()

summary.to_csv(SUMMARY_FILE)

print("\nFeature summary:")

print(summary.round(3))


# --------------------------------------------------
# 9. CORRELATION REDUNDANCY CLASSIFICATION
# --------------------------------------------------

print("\nChecking potentially strong relationships...")

pairs = []

for i in range(len(feature_columns)):

    for j in range(i + 1, len(feature_columns)):

        first = feature_columns[i]

        second = feature_columns[j]

        valid = df[
            [first, second]
        ].dropna()

        if len(valid) >= 3:

            rho = valid[first].corr(
                valid[second],
                method="spearman"
            )

            if abs(rho) >= 0.70:

                relationship = "STRONG_ASSOCIATION"

            elif abs(rho) >= 0.40:

                relationship = "MODERATE_ASSOCIATION"

            else:

                relationship = "WEAK_ASSOCIATION"

            pairs.append({

                "feature_1": first,

                "feature_2": second,

                "spearman_correlation": rho,

                "sample_size": len(valid),

                "relationship": relationship
            })


pair_results = pd.DataFrame(pairs)

pair_results.to_csv(
    PROCESSED_PATH / "lci_feature_pair_relationships.csv",
    index=False
)

print("\nPairwise relationships:")

print(pair_results.round(3).to_string(index=False))


# --------------------------------------------------
# 10. SAVE FINAL MERGED FEATURES
# --------------------------------------------------

df.to_csv(
    PROCESSED_PATH / "lci_combined_features.csv",
    index=False
)

print("\nCombined feature dataset saved.")

print("\nLCI FEATURE RELATIONSHIP ANALYSIS COMPLETED.")
