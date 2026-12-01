import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "lpri_date_level_features.csv"

OUTPUT_FILE = PROCESSED_PATH / "lci_date_level_volatility.csv"
SUMMARY_FILE = PROCESSED_PATH / "lci_date_level_volatility_summary.csv"

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading learner-date assessment data...")

df = pd.read_csv(INPUT_FILE)

print("Input dataset shape:", df.shape)

# --------------------------------------------------
# 3. VALIDATE REQUIRED COLUMNS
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

# --------------------------------------------------
# 4. CLEAN DATA
# --------------------------------------------------

df["mean_percentile"] = pd.to_numeric(
    df["mean_percentile"], errors="coerce"
)

df["date"] = pd.to_numeric(
    df["date"], errors="coerce"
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
# 5. AGGREGATE BY LEARNER AND COURSE DAY
# --------------------------------------------------

print("\nPreparing distinct learner-date records...")

# The input is already aggregated by learner and date.
# This additional grouping ensures one record per learner-date.

date_level = (
    df.groupby(
        ["unified_learner_id", "date"],
        as_index=False
    )
    .agg(
        daily_assessment_percentile=(
            "mean_percentile", "mean"
        ),
        assessments_on_day=(
            "assessment_count", "sum"
        )
    )
)

date_level = date_level.sort_values(
    ["unified_learner_id", "date"]
).reset_index(drop=True)

print("Distinct learner-date records:", len(date_level))

# --------------------------------------------------
# 6. CALCULATE CHANGES BETWEEN DISTINCT DAYS
# --------------------------------------------------

print("\nCalculating changes between distinct course days...")

grouped = date_level.groupby("unified_learner_id")

date_level["previous_date"] = grouped["date"].shift(1)

date_level["previous_daily_percentile"] = grouped[
    "daily_assessment_percentile"
].shift(1)

date_level["performance_change"] = (
    date_level["daily_assessment_percentile"]
    - date_level["previous_daily_percentile"]
)

date_level["absolute_performance_change"] = (
    date_level["performance_change"].abs()
)

transitions = date_level.dropna(
    subset=["performance_change"]
).copy()

# --------------------------------------------------
# 7. CALCULATE LEARNER-LEVEL VOLATILITY
# --------------------------------------------------

print("\nCalculating learner-level temporal stability...")

learner_features = (
    transitions.groupby("unified_learner_id")
    .agg(
        distinct_day_transitions=(
            "performance_change", "count"
        ),
        mean_absolute_change=(
            "absolute_performance_change", "mean"
        ),
        change_std=(
            "performance_change", "std"
        ),
        mean_performance_change=(
            "performance_change", "mean"
        ),
        improvement_count=(
            "performance_change",
            lambda x: (x > 0).sum()
        ),
        decline_count=(
            "performance_change",
            lambda x: (x < 0).sum()
        ),
        unchanged_count=(
            "performance_change",
            lambda x: (x == 0).sum()
        )
    )
    .reset_index()
)

learner_features["improvement_percentage"] = (
    learner_features["improvement_count"]
    / learner_features["distinct_day_transitions"]
) * 100

learner_features["decline_percentage"] = (
    learner_features["decline_count"]
    / learner_features["distinct_day_transitions"]
) * 100

learner_features["unchanged_percentage"] = (
    learner_features["unchanged_count"]
    / learner_features["distinct_day_transitions"]
) * 100

# --------------------------------------------------
# 8. EVIDENCE SUFFICIENCY
# --------------------------------------------------

learner_features["temporal_evidence_status"] = np.where(
    learner_features["distinct_day_transitions"] >= 2,
    "SUFFICIENT_FOR_TEMPORAL_VOLATILITY",
    "LIMITED_TEMPORAL_EVIDENCE"
)

# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

learner_features.to_csv(OUTPUT_FILE, index=False)

# --------------------------------------------------
# 10. GENERATE SUMMARY
# --------------------------------------------------

summary = learner_features[
    [
        "distinct_day_transitions",
        "mean_absolute_change",
        "change_std",
        "mean_performance_change",
        "improvement_percentage",
        "decline_percentage",
        "unchanged_percentage"
    ]
].describe().round(3)

summary.to_csv(SUMMARY_FILE)

# --------------------------------------------------
# 11. DISPLAY RESULTS
# --------------------------------------------------

print("\n========== DATE-LEVEL LCI VOLATILITY ANALYSIS ==========")

print("\nLearner-date records:", len(date_level))

print(
    "Learner contexts with at least two distinct dates:",
    date_level.groupby("unified_learner_id")["date"]
    .nunique().ge(2).sum()
)

print(
    "Learner contexts with at least two transitions:",
    (learner_features["distinct_day_transitions"] >= 2).sum()
)

print(
    "Learner contexts with limited temporal evidence:",
    (learner_features["distinct_day_transitions"] < 2).sum()
)

print("\nVolatility summary:")
print(summary)

print("\nEvidence status:")
print(learner_features["temporal_evidence_status"].value_counts())

print("\nLearner-level results saved to:")
print(OUTPUT_FILE)

print("\nSummary saved to:")
print(SUMMARY_FILE)

print("\nDATE-LEVEL LCI VOLATILITY ANALYSIS COMPLETED.")
