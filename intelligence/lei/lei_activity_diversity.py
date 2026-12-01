import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "vle_activity_type_summary.csv"

OUTPUT_FILE = PROCESSED_PATH / "lei_activity_diversity_features.csv"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 70)
print("LEI ACTIVITY DIVERSITY ANALYSIS")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print("\nInput records:", len(df))

# --------------------------------------------------
# VALIDATE REQUIRED COLUMNS
# --------------------------------------------------

required_columns = [
    "id_student",
    "code_module",
    "code_presentation",
    "activity_type",
    "activity_clicks",
    "activity_interactions"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

# --------------------------------------------------
# CREATE UNIFIED LEARNER ID
# --------------------------------------------------

df["unified_learner_id"] = (
    df["id_student"].astype(str) + "_" +
    df["code_module"].astype(str) + "_" +
    df["code_presentation"].astype(str)
)

# --------------------------------------------------
# AGGREGATE ACTIVITY DIVERSITY
# --------------------------------------------------

results = []

for learner_id, group in df.groupby("unified_learner_id"):

    total_activity_types = group["activity_type"].nunique()

    total_clicks = group["activity_clicks"].sum()

    total_interactions = group["activity_interactions"].sum()

    active_activity_types = (
        group.loc[
            (group["activity_clicks"] > 0) |
            (group["activity_interactions"] > 0),
            "activity_type"
        ].nunique()
    )

    # Calculate activity distribution
    if total_interactions > 0:

        proportions = (
            group["activity_interactions"] /
            total_interactions
        )

        # Shannon entropy
        entropy = -np.sum(
            proportions * np.log(proportions)
        )

        # Normalize entropy to a 0-1 range
        if total_activity_types > 1:
            normalized_entropy = (
                entropy / np.log(total_activity_types)
            )
        else:
            normalized_entropy = 0.0

    else:
        entropy = np.nan
        normalized_entropy = np.nan

    results.append({

        "unified_learner_id": learner_id,

        "total_activity_types": total_activity_types,

        "active_activity_types": active_activity_types,

        "total_activity_clicks": total_clicks,

        "total_activity_interactions": total_interactions,

        "activity_entropy": entropy,

        "normalized_activity_diversity": normalized_entropy

    })


# --------------------------------------------------
# CREATE FEATURE DATAFRAME
# --------------------------------------------------

features = pd.DataFrame(results)

# --------------------------------------------------
# DESCRIPTIVE ANALYSIS
# --------------------------------------------------

print("\n1. Dataset dimensions")
print(features.shape)

print("\n2. Activity diversity statistics")

print(
    features[
        [
            "total_activity_types",
            "active_activity_types",
            "total_activity_clicks",
            "total_activity_interactions",
            "activity_entropy",
            "normalized_activity_diversity"
        ]
    ].describe().round(3)
)

print("\n3. Missing values")

print(features.isnull().sum())

print("\n4. Activity diversity distribution")

print(
    features["normalized_activity_diversity"]
    .describe()
    .round(3)
)

print("\n5. Highest activity diversity examples")

print(
    features.sort_values(
        "normalized_activity_diversity",
        ascending=False
    ).head(10).to_string(index=False)
)

# --------------------------------------------------
# SAVE OUTPUT
# --------------------------------------------------

features.to_csv(OUTPUT_FILE, index=False)

print("\nOutput saved to:")
print(OUTPUT_FILE)

print("\nLEI ACTIVITY DIVERSITY ANALYSIS COMPLETED")
