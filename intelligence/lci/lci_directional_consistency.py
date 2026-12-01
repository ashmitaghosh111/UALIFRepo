import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "lpri_assessment_progression.csv"

OUTPUT_FILE = PROCESSED_PATH / "lci_directional_consistency.csv"

SUMMARY_FILE = PROCESSED_PATH / "lci_directional_summary.csv"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading chronological progression data...")

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "unified_learner_id",
    "date",
    "assessment_percentile"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. DATA PREPARATION
# --------------------------------------------------

df["date"] = pd.to_numeric(
    df["date"], errors="coerce"
)

df["assessment_percentile"] = pd.to_numeric(
    df["assessment_percentile"], errors="coerce"
)

df = df.dropna(
    subset=[
        "unified_learner_id",
        "date",
        "assessment_percentile"
    ]
)

df = df.sort_values(
    ["unified_learner_id", "date"],
    kind="mergesort"
)

print("\nValid assessment records:", len(df))


# --------------------------------------------------
# 4. CALCULATE CONSECUTIVE CHANGES
# --------------------------------------------------

print("\nCalculating consecutive performance directions...")

grouped = df.groupby(
    "unified_learner_id",
    sort=False
)

df["previous_date"] = grouped["date"].shift(1)

df["percentile_change"] = grouped[
    "assessment_percentile"
].diff()

# Exclude same-day assessment transitions.
valid_transition = (
    df["percentile_change"].notna()
    & (df["date"] > df["previous_date"])
)

df.loc[
    ~valid_transition,
    "percentile_change"
] = np.nan


# --------------------------------------------------
# 5. CLASSIFY DIRECTION
# --------------------------------------------------

def get_direction(value):

    if pd.isna(value):
        return np.nan

    if value > 0:
        return "UP"

    elif value < 0:
        return "DOWN"

    else:
        return "UNCHANGED"


df["direction"] = df[
    "percentile_change"
].apply(get_direction)


# --------------------------------------------------
# 6. CALCULATE DIRECTIONAL PERSISTENCE
# --------------------------------------------------

def calculate_directional_features(group):

    directions = group["direction"].dropna()

    # Zero-change transitions are excluded.
    nonzero_directions = directions[
        directions.isin(["UP", "DOWN"])
    ]

    direction_pairs = list(
        zip(
            nonzero_directions.iloc[:-1],
            nonzero_directions.iloc[1:]
        )
    )

    comparable_pairs = len(direction_pairs)

    if comparable_pairs > 0:

        same_direction = sum(
            first == second
            for first, second in direction_pairs
        )

        reversal_count = (
            comparable_pairs - same_direction
        )

        directional_consistency = (
            same_direction / comparable_pairs
        ) * 100

        direction_reversal_percentage = (
            reversal_count / comparable_pairs
        ) * 100

    else:

        same_direction = np.nan
        reversal_count = np.nan
        directional_consistency = np.nan
        direction_reversal_percentage = np.nan

    upward_count = (
        nonzero_directions == "UP"
    ).sum()

    downward_count = (
        nonzero_directions == "DOWN"
    ).sum()

    unchanged_count = (
        directions == "UNCHANGED"
    ).sum()

    return pd.Series({

        "transition_count": len(directions),

        "directional_transition_count": len(
            nonzero_directions
        ),

        "comparable_direction_pairs": comparable_pairs,

        "same_direction_pairs": same_direction,

        "direction_reversal_count": reversal_count,

        "upward_transition_count": upward_count,

        "downward_transition_count": downward_count,

        "unchanged_transition_count": unchanged_count,

        "directional_consistency_percentage":
            directional_consistency,

        "direction_reversal_percentage":
            direction_reversal_percentage,

        "directional_evidence_status": (
            "SUFFICIENT_FOR_DIRECTIONAL_ANALYSIS"
            if comparable_pairs >= 1
            else "INSUFFICIENT_DIRECTIONAL_EVIDENCE"
        )
    })


# --------------------------------------------------
# 7. AGGREGATE LEARNER CONTEXTS
# --------------------------------------------------

print("\nAggregating learner-level directional features...")

results = (
    df.groupby("unified_learner_id")
    .apply(calculate_directional_features)
    .reset_index()
)


# --------------------------------------------------
# 8. VALIDATE RESULTS
# --------------------------------------------------

print("\n========== DIRECTIONAL CONSISTENCY ANALYSIS ==========")

print("\nLearner contexts:", len(results))

print("\nDirectional consistency distribution:")

print(
    results["directional_consistency_percentage"]
    .describe()
    .round(2)
)

print("\nDirection reversal distribution:")

print(
    results["direction_reversal_percentage"]
    .describe()
    .round(2)
)

print("\nEvidence status:")

print(
    results["directional_evidence_status"]
    .value_counts()
)

# Validate that consistency and reversal sum to 100.
valid_rows = results.dropna(
    subset=[
        "directional_consistency_percentage",
        "direction_reversal_percentage"
    ]
)

if not np.allclose(
    valid_rows["directional_consistency_percentage"]
    + valid_rows["direction_reversal_percentage"],
    100,
    atol=1e-6
):
    raise ValueError(
        "Directional consistency validation failed."
    )

print("\nDirectional percentage validation passed.")


# --------------------------------------------------
# 9. SAVE LEARNER-LEVEL RESULTS
# --------------------------------------------------

results.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nDirectional consistency report saved:")
print(OUTPUT_FILE)


# --------------------------------------------------
# 10. SAVE SUMMARY
# --------------------------------------------------

summary = pd.DataFrame({

    "metric": [
        "total_learner_contexts",
        "contexts_with_directional_evidence",
        "contexts_without_directional_evidence",
        "mean_directional_consistency",
        "median_directional_consistency",
        "mean_direction_reversal_percentage",
        "median_direction_reversal_percentage"
    ],

    "value": [

        len(results),

        (
            results["directional_evidence_status"]
            == "SUFFICIENT_FOR_DIRECTIONAL_ANALYSIS"
        ).sum(),

        (
            results["directional_evidence_status"]
            == "INSUFFICIENT_DIRECTIONAL_EVIDENCE"
        ).sum(),

        results[
            "directional_consistency_percentage"
        ].mean(),

        results[
            "directional_consistency_percentage"
        ].median(),

        results[
            "direction_reversal_percentage"
        ].mean(),

        results[
            "direction_reversal_percentage"
        ].median()
    ]
})

summary.to_csv(
    SUMMARY_FILE,
    index=False
)

print("\nSummary report saved:")
print(SUMMARY_FILE)

print("\nDIRECTIONAL CONSISTENCY ANALYSIS COMPLETED SUCCESSFULLY.")
