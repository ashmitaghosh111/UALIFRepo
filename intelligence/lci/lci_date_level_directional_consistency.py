import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "lpri_date_level_features.csv"

OUTPUT_FILE = PROCESSED_PATH / "lci_date_level_directional.csv"
SUMMARY_FILE = PROCESSED_PATH / "lci_date_level_directional_summary.csv"

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading learner-date assessment data...")

df = pd.read_csv(INPUT_FILE)

print("Input dataset shape:", df.shape)

# --------------------------------------------------
# 3. VALIDATE AND CLEAN DATA
# --------------------------------------------------

required_columns = [
    "unified_learner_id",
    "date",
    "mean_percentile"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df["date"] = pd.to_numeric(df["date"], errors="coerce")

df["mean_percentile"] = pd.to_numeric(
    df["mean_percentile"], errors="coerce"
)

df = df.dropna(
    subset=[
        "unified_learner_id",
        "date",
        "mean_percentile"
    ]
).copy()

df = df[
    df["mean_percentile"].between(0, 100)
].copy()

# --------------------------------------------------
# 4. PREPARE DISTINCT LEARNER-DATE RECORDS
# --------------------------------------------------

print("\nPreparing learner-date records...")

date_level = (
    df.groupby(
        ["unified_learner_id", "date"],
        as_index=False
    )
    .agg(
        daily_assessment_percentile=(
            "mean_percentile", "mean"
        )
    )
)

date_level = date_level.sort_values(
    ["unified_learner_id", "date"]
).reset_index(drop=True)

# --------------------------------------------------
# 5. CALCULATE TEMPORAL CHANGES
# --------------------------------------------------

print("\nCalculating consecutive daily changes...")

grouped = date_level.groupby("unified_learner_id")

date_level["performance_change"] = grouped[
    "daily_assessment_percentile"
].diff()

transitions = date_level.dropna(
    subset=["performance_change"]
).copy()

# Use a small tolerance for floating-point equality
tolerance = 1e-9

transitions["direction"] = np.select(
    [
        transitions["performance_change"] > tolerance,
        transitions["performance_change"] < -tolerance
    ],
    [
        "IMPROVED",
        "DECLINED"
    ],
    default="UNCHANGED"
)

# --------------------------------------------------
# 6. CALCULATE DIRECTIONAL CONSISTENCY
# --------------------------------------------------

print("\nCalculating directional consistency...")

# Exclude unchanged transitions from direction comparisons
nonzero = transitions[
    transitions["direction"] != "UNCHANGED"
].copy()

nonzero = nonzero.sort_values(
    ["unified_learner_id", "date"]
)

nonzero["previous_direction"] = (
    nonzero.groupby("unified_learner_id")["direction"]
    .shift(1)
)

nonzero["direction_pair"] = np.where(
    nonzero["previous_direction"].notna(),
    (
        nonzero["direction"]
        == nonzero["previous_direction"]
    ),
    np.nan
)

# --------------------------------------------------
# 7. AGGREGATE LEARNER-LEVEL FEATURES
# --------------------------------------------------

direction_features = (
    nonzero.groupby("unified_learner_id")
    .agg(
        nonzero_transition_count=("direction", "count"),
        directional_pair_count=("direction_pair", "count"),
        consistent_direction_pairs=("direction_pair", "sum")
    )
    .reset_index()
)

direction_features["directional_consistency_percentage"] = (
    direction_features["consistent_direction_pairs"]
    / direction_features["directional_pair_count"]
) * 100

direction_features["directional_reversal_percentage"] = (
    100 - direction_features[
        "directional_consistency_percentage"
    ]
)

# --------------------------------------------------
# 8. DETERMINE PREDOMINANT DIRECTION
# --------------------------------------------------

direction_counts = (
    nonzero.groupby(
        ["unified_learner_id", "direction"]
    )
    .size()
    .unstack(fill_value=0)
)

for col in ["IMPROVED", "DECLINED"]:
    if col not in direction_counts.columns:
        direction_counts[col] = 0

direction_counts["predominant_direction"] = np.select(
    [
        direction_counts["IMPROVED"] >
        direction_counts["DECLINED"],

        direction_counts["DECLINED"] >
        direction_counts["IMPROVED"]
    ],
    [
        "PREDOMINANTLY_IMPROVING",
        "PREDOMINANTLY_DECLINING"
    ],
    default="BALANCED_DIRECTION"
)

direction_counts = direction_counts.reset_index()

direction_features = direction_features.merge(
    direction_counts[
        ["unified_learner_id", "predominant_direction"]
    ],
    on="unified_learner_id",
    how="left"
)

# --------------------------------------------------
# 9. EVIDENCE SUFFICIENCY
# --------------------------------------------------

direction_features["directional_evidence_status"] = np.where(
    direction_features["directional_pair_count"] >= 1,
    "SUFFICIENT_FOR_DIRECTIONAL_COMPARISON",
    "INSUFFICIENT_DIRECTIONAL_EVIDENCE"
)

# --------------------------------------------------
# 10. SAVE RESULTS
# --------------------------------------------------

direction_features.to_csv(OUTPUT_FILE, index=False)

summary = direction_features[
    [
        "nonzero_transition_count",
        "directional_pair_count",
        "directional_consistency_percentage",
        "directional_reversal_percentage"
    ]
].describe().round(3)

summary.to_csv(SUMMARY_FILE)

# --------------------------------------------------
# 11. DISPLAY RESULTS
# --------------------------------------------------

print("\n========== DATE-LEVEL DIRECTIONAL ANALYSIS ==========")

print("\nDistinct learner-date records:", len(date_level))

print("Total temporal transitions:", len(transitions))

print("Non-zero directional transitions:", len(nonzero))

print(
    "\nLearner contexts with comparable direction pairs:",
    direction_features["directional_pair_count"].gt(0).sum()
)

print(
    "Learner contexts with insufficient directional evidence:",
    direction_features["directional_pair_count"].eq(0).sum()
)

print("\nPredominant direction:")
print(direction_features["predominant_direction"].value_counts())

print("\nDirectional consistency summary:")
print(summary)

print("\nResults saved to:")
print(OUTPUT_FILE)

print("\nSummary saved to:")
print(SUMMARY_FILE)

print("\nDATE-LEVEL DIRECTIONAL ANALYSIS COMPLETED.")