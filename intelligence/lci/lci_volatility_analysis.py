import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "lpri_assessment_progression.csv"

OUTPUT_FILE = PROCESSED_PATH / "lci_volatility_analysis.csv"

SUMMARY_FILE = PROCESSED_PATH / "lci_volatility_summary.csv"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading chronological assessment progression data...")

df = pd.read_csv(INPUT_FILE)

print("Dataset shape:", df.shape)

required_columns = [
    "unified_learner_id",
    "assessment_percentile",
    "date",
    "percentile_change",
    "progression_status"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# --------------------------------------------------
# 3. DATA PREPARATION
# --------------------------------------------------

df["date"] = pd.to_numeric(df["date"], errors="coerce")

df["assessment_percentile"] = pd.to_numeric(
    df["assessment_percentile"],
    errors="coerce"
)

df["percentile_change"] = pd.to_numeric(
    df["percentile_change"],
    errors="coerce"
)

df = df.dropna(
    subset=[
        "unified_learner_id",
        "date",
        "assessment_percentile"
    ]
)

# Preserve chronological ordering.
# Stable sorting preserves existing order for tied dates.
df = df.sort_values(
    ["unified_learner_id", "date"],
    kind="mergesort"
)

print("\nValid chronological assessment records:", len(df))


# --------------------------------------------------
# 4. CALCULATE CONSECUTIVE CHANGES
# --------------------------------------------------

print("\nCalculating consecutive percentile changes...")

grouped = df.groupby(
    "unified_learner_id",
    sort=False
)

df["calculated_change"] = grouped[
    "assessment_percentile"
].diff()

# A transition is valid only when the learner has
# a previous assessment on a different course day.
df["previous_date"] = grouped["date"].shift(1)

df["valid_transition"] = (
    df["calculated_change"].notna()
    & (df["date"] > df["previous_date"])
)

df.loc[
    ~df["valid_transition"],
    "calculated_change"
] = np.nan

df["absolute_change"] = df[
    "calculated_change"
].abs()


# --------------------------------------------------
# 5. CLASSIFY TRANSITION DIRECTIONS
# --------------------------------------------------

def classify_transition(value):

    if pd.isna(value):
        return np.nan

    if value > 0:
        return "IMPROVED"

    elif value < 0:
        return "DECLINED"

    else:
        return "UNCHANGED"


df["transition_status"] = df[
    "calculated_change"
].apply(classify_transition)


# --------------------------------------------------
# 6. AGGREGATE LEARNER-LEVEL FEATURES
# --------------------------------------------------

print("\nCalculating learner-level volatility features...")

def calculate_features(group):

    changes = group["calculated_change"].dropna()

    absolute_changes = group["absolute_change"].dropna()

    statuses = group["transition_status"].dropna()

    transition_count = len(changes)

    result = {
        "assessment_count": len(group),

        "transition_count": transition_count,

        "mean_absolute_change": (
            absolute_changes.mean()
            if transition_count > 0 else np.nan
        ),

        "change_std": (
            changes.std()
            if transition_count >= 2 else np.nan
        ),

        "improvement_percentage": (
            (statuses == "IMPROVED").mean() * 100
            if transition_count > 0 else np.nan
        ),

        "decline_percentage": (
            (statuses == "DECLINED").mean() * 100
            if transition_count > 0 else np.nan
        ),

        "unchanged_percentage": (
            (statuses == "UNCHANGED").mean() * 100
            if transition_count > 0 else np.nan
        ),

        "volatility_evidence_status": (
            "SUFFICIENT_FOR_VOLATILITY_ANALYSIS"
            if transition_count >= 2
            else "INSUFFICIENT_TRANSITIONS"
        )
    }

    return pd.Series(result)


volatility = (
    df.groupby("unified_learner_id")
    .apply(calculate_features)
    .reset_index()
)


# --------------------------------------------------
# 7. ADD RAW SCORE VARIABILITY
# --------------------------------------------------

raw_variability_file = (
    PROCESSED_PATH / "lci_feature_analysis.csv"
)

if raw_variability_file.exists():

    raw_df = pd.read_csv(raw_variability_file)

    if (
        "unified_learner_id" in raw_df.columns
        and "score_std" in raw_df.columns
    ):

        volatility = volatility.merge(
            raw_df[
                ["unified_learner_id", "score_std"]
            ],
            on="unified_learner_id",
            how="left"
        )

        print("\nRaw-score variability successfully merged.")

    else:
        print(
            "\nRaw variability columns unavailable; "
            "skipping merge."
        )


# --------------------------------------------------
# 8. VALIDATE RESULTS
# --------------------------------------------------

print("\n========== LCI VOLATILITY ANALYSIS ==========")

print("\nLearner contexts:", len(volatility))

print("\nTransition count distribution:")

print(
    volatility["transition_count"].describe().round(2)
)

print("\nMean absolute change distribution:")

print(
    volatility["mean_absolute_change"]
    .describe()
    .round(2)
)

print("\nChange standard deviation distribution:")

print(
    volatility["change_std"]
    .describe()
    .round(2)
)

print("\nEvidence status:")

print(
    volatility["volatility_evidence_status"]
    .value_counts()
)

# Validate direction percentages.
direction_total = (
    volatility["improvement_percentage"]
    + volatility["decline_percentage"]
    + volatility["unchanged_percentage"]
)

valid_direction_rows = direction_total.dropna()

if not np.allclose(
    valid_direction_rows,
    100.0,
    atol=1e-6
):
    raise ValueError(
        "Transition direction percentages do not sum to 100."
    )

print("\nTransition direction percentage validation passed.")


# --------------------------------------------------
# 9. SAVE LEARNER-LEVEL RESULTS
# --------------------------------------------------

volatility.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nLearner-level volatility report saved:")
print(OUTPUT_FILE)


# --------------------------------------------------
# 10. GENERATE SUMMARY REPORT
# --------------------------------------------------

summary = pd.DataFrame({
    "metric": [
        "learner_contexts",
        "contexts_with_sufficient_volatility_evidence",
        "contexts_with_insufficient_transitions",
        "mean_absolute_change_mean",
        "mean_absolute_change_median",
        "change_std_mean",
        "change_std_median",
        "improvement_percentage_mean",
        "decline_percentage_mean",
        "unchanged_percentage_mean"
    ],

    "value": [
        len(volatility),

        (
            volatility["volatility_evidence_status"]
            == "SUFFICIENT_FOR_VOLATILITY_ANALYSIS"
        ).sum(),

        (
            volatility["volatility_evidence_status"]
            == "INSUFFICIENT_TRANSITIONS"
        ).sum(),

        volatility["mean_absolute_change"].mean(),

        volatility["mean_absolute_change"].median(),

        volatility["change_std"].mean(),

        volatility["change_std"].median(),

        volatility["improvement_percentage"].mean(),

        volatility["decline_percentage"].mean(),

        volatility["unchanged_percentage"].mean()
    ]
})

summary.to_csv(
    SUMMARY_FILE,
    index=False
)

print("\nSummary report saved:")
print(SUMMARY_FILE)

print("\nLCI VOLATILITY ANALYSIS COMPLETED SUCCESSFULLY.")
