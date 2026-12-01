import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# UALIF - LEARNING ENGAGEMENT INDEX (LEI)
# INTERPRETATION AND EVIDENCE-QUALITY LAYER
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "lei_weight_sensitivity_scores.csv"
DIVERSITY_FILE = PROCESSED_PATH / "lei_activity_diversity_features.csv"

OUTPUT_FILE = PROCESSED_PATH / "lei_interpreted_profiles.csv"
SUMMARY_FILE = PROCESSED_PATH / "lei_interpretation_summary.csv"

print("=" * 75)
print("UALIF - LEI INTERPRETATION AND EVIDENCE-QUALITY LAYER")
print("=" * 75)


# ------------------------------------------------------------
# 1. LOAD DATASETS
# ------------------------------------------------------------

print("\n1. LOADING DATASETS")

lei = pd.read_csv(INPUT_FILE)
diversity = pd.read_csv(DIVERSITY_FILE)

print("LEI dataset:", lei.shape)
print("Diversity dataset:", diversity.shape)

required_lei_columns = [
    "unified_learner_id",
    "scenario_d",
    "engagement_volume",
    "activity_breadth",
    "activity_evenness",
    "normalized_activity_diversity"
]

required_diversity_columns = [
    "unified_learner_id",
    "total_activity_types",
    "total_activity_interactions"
]

for column in required_lei_columns:
    if column not in lei.columns:
        raise KeyError(
            f"Required column missing from LEI dataset: {column}"
        )

for column in required_diversity_columns:
    if column not in diversity.columns:
        raise KeyError(
            f"Required column missing from diversity dataset: {column}"
        )


# ------------------------------------------------------------
# 2. MERGE ENGAGEMENT EVIDENCE
# ------------------------------------------------------------

print("\n2. MERGING ENGAGEMENT EVIDENCE")

# Select only the required diversity columns.
# normalized_activity_diversity is already present in the LEI file.

diversity_subset = diversity[
    required_diversity_columns
].copy()

df = lei.merge(
    diversity_subset,
    on="unified_learner_id",
    how="left",
    validate="one_to_one"
)

df.rename(
    columns={"scenario_d": "lei_score"},
    inplace=True
)

print("Merged dataset:", df.shape)

# ------------------------------------------------------------
# 3. NUMERIC CONVERSION AND MISSING VALUE VALIDATION
# ------------------------------------------------------------

print("\n3. VALIDATING DATA")

numeric_columns = [
    "lei_score",
    "engagement_volume",
    "activity_breadth",
    "activity_evenness",
    "normalized_activity_diversity",
    "total_activity_interactions",
    "total_activity_types"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

missing_before = df[numeric_columns].isna().sum()

print("\nMissing values before filtering:")
print(missing_before.to_string())

df = df.dropna(
    subset=numeric_columns
).copy()

print("\nValid learner contexts:", len(df))


# ------------------------------------------------------------
# 4. FLOATING-POINT PRECISION VALIDATION
# ------------------------------------------------------------

print("\n4. VALIDATING NORMALIZED ACTIVITY DIVERSITY")

tolerance = 1e-9

invalid_diversity = ~df[
    "normalized_activity_diversity"
].between(
    -tolerance,
    1 + tolerance
)

if invalid_diversity.any():
    raise ValueError(
        "Normalized activity diversity contains values "
        "outside the acceptable 0-1 range."
    )

# Correct negligible floating-point deviations.

df["normalized_activity_diversity"] = (
    df["normalized_activity_diversity"].clip(0, 1)
)

print("Normalized diversity range:")
print(
    round(df["normalized_activity_diversity"].min(), 6),
    "to",
    round(df["normalized_activity_diversity"].max(), 6)
)


# ------------------------------------------------------------
# 5. VALIDATE LEI COMPONENTS AND SCORE
# ------------------------------------------------------------

print("\n5. VALIDATING LEI SCORE AND COMPONENTS")

for column in [
    "lei_score",
    "engagement_volume",
    "activity_breadth",
    "activity_evenness"
]:
    if not df[column].between(
        -tolerance,
        100 + tolerance
    ).all():
        raise ValueError(
            f"{column} contains values outside the 0-100 range."
        )

if (df["total_activity_interactions"] < 1).any():
    raise ValueError(
        "Unexpected zero or negative interaction counts."
    )

if (df["total_activity_types"] < 1).any():
    raise ValueError(
        "Unexpected zero or negative activity type counts."
    )

print("LEI score range:",
      round(df["lei_score"].min(), 2),
      "to",
      round(df["lei_score"].max(), 2))

print("All score and component validations passed.")


# ------------------------------------------------------------
# 6. CLASSIFY ENGAGEMENT LEVEL
# ------------------------------------------------------------

print("\n6. CLASSIFYING ENGAGEMENT LEVEL")

# Exploratory interpretation bands.
# These are not validated academic performance grades.

df["engagement_level"] = pd.cut(
    df["lei_score"],
    bins=[-0.001, 25, 50, 75, 100],
    labels=[
        "Low Engagement",
        "Developing Engagement",
        "Good Engagement",
        "High Engagement"
    ],
    include_lowest=True
)


# ------------------------------------------------------------
# 7. CLASSIFY EVIDENCE SUFFICIENCY
# ------------------------------------------------------------

print("\n7. ASSESSING EVIDENCE SUFFICIENCY")

def classify_evidence(interactions):

    if interactions <= 10:
        return "Very Limited Evidence"

    elif interactions <= 25:
        return "Limited Evidence"

    elif interactions <= 50:
        return "Moderate Evidence"

    elif interactions <= 100:
        return "Good Evidence"

    else:
        return "Extensive Evidence"


df["evidence_sufficiency"] = (
    df["total_activity_interactions"].apply(
        classify_evidence
    )
)


# ------------------------------------------------------------
# 8. IDENTIFY ENGAGEMENT PATTERN
# ------------------------------------------------------------

print("\n8. IDENTIFYING ENGAGEMENT PATTERNS")

def classify_engagement_pattern(row):

    volume = row["engagement_volume"]
    breadth = row["activity_breadth"]
    evenness = row["activity_evenness"]

    if volume >= 60 and breadth >= 60:
        return "High Volume and Broad Activity"

    elif volume >= 60 and breadth < 60:
        return "High Volume and Focused Activity"

    elif volume < 40 and breadth >= 60:
        return "Broad but Low-Volume Activity"

    elif volume < 40 and breadth < 40:
        return "Limited Engagement Activity"

    elif evenness >= 80:
        return "Relatively Distributed Activity"

    else:
        return "Moderate or Mixed Engagement"


df["engagement_pattern"] = df.apply(
    classify_engagement_pattern,
    axis=1
)


# ------------------------------------------------------------
# 9. GENERATE EXPLAINABLE INTERPRETATION
# ------------------------------------------------------------

print("\n9. GENERATING EXPLAINABLE INTERPRETATIONS")

def generate_interpretation(row):

    pattern = row["engagement_pattern"]
    evidence = row["evidence_sufficiency"]

    if evidence == "Very Limited Evidence":
        return (
            "The available interaction evidence is very limited. "
            "The engagement score should be interpreted cautiously."
        )

    elif evidence == "Limited Evidence":
        return (
            "The learner has a limited volume of recorded interactions. "
            "Additional evidence may improve the confidence of interpretation."
        )

    elif pattern == "High Volume and Broad Activity":
        return (
            "The learner demonstrates relatively high interaction volume "
            "across a broad range of digital learning activity types."
        )

    elif pattern == "High Volume and Focused Activity":
        return (
            "The learner demonstrates high interaction volume concentrated "
            "across a comparatively narrower range of activity types."
        )

    elif pattern == "Broad but Low-Volume Activity":
        return (
            "The learner accesses a broad range of activity types, "
            "although the overall interaction volume is comparatively low."
        )

    elif pattern == "Limited Engagement Activity":
        return (
            "The available evidence indicates comparatively low interaction "
            "volume and limited activity breadth."
        )

    elif pattern == "Relatively Distributed Activity":
        return (
            "The recorded interactions are relatively distributed across "
            "the activity types accessed by the learner."
        )

    else:
        return (
            "The learner exhibits a mixed engagement pattern across "
            "interaction volume, activity breadth and activity distribution."
        )


df["explainable_interpretation"] = df.apply(
    generate_interpretation,
    axis=1
)


# ------------------------------------------------------------
# 10. GENERATE INTERPRETATION LIMITATIONS
# ------------------------------------------------------------

print("\n10. ADDING INTERPRETATION LIMITATIONS")

def generate_limitation(row):

    limitations = []

    if row["evidence_sufficiency"] in [
        "Very Limited Evidence",
        "Limited Evidence"
    ]:
        limitations.append(
            "Limited interaction evidence"
        )

    limitations.append(
        "Clickstream activity does not directly measure attention, "
        "comprehension or learning effectiveness"
    )

    limitations.append(
        "LEI represents recorded engagement behaviour, "
        "not academic achievement"
    )

    return "; ".join(limitations)


df["interpretation_limitations"] = df.apply(
    generate_limitation,
    axis=1
)


# ------------------------------------------------------------
# 11. GENERATE INDIVIDUAL LEARNER PROFILES
# ------------------------------------------------------------

print("\n11. GENERATING INDIVIDUAL LEARNER PROFILES")

profile_columns = [
    "unified_learner_id",
    "lei_score",
    "engagement_level",
    "evidence_sufficiency",
    "engagement_pattern",
    "engagement_volume",
    "activity_breadth",
    "activity_evenness",
    "total_activity_interactions",
    "total_activity_types",
    "normalized_activity_diversity",
    "explainable_interpretation",
    "interpretation_limitations"
]

profiles = df[profile_columns].copy()

profiles.to_csv(
    OUTPUT_FILE,
    index=False
)

print("Individual profiles saved:", OUTPUT_FILE)


# ------------------------------------------------------------
# 12. GENERATE AGGREGATED INTERPRETATION SUMMARY
# ------------------------------------------------------------

print("\n12. GENERATING INTERPRETATION SUMMARY")

summary = (
    df.groupby(
        ["engagement_level", "evidence_sufficiency"],
        observed=False
    )
    .agg(
        learner_contexts=("unified_learner_id", "count"),
        mean_lei=("lei_score", "mean"),
        median_lei=("lei_score", "median"),
        mean_interactions=("total_activity_interactions", "mean"),
        mean_activity_types=("total_activity_types", "mean"),
        mean_volume=("engagement_volume", "mean"),
        mean_breadth=("activity_breadth", "mean"),
        mean_evenness=("activity_evenness", "mean")
    )
    .reset_index()
)

summary.to_csv(
    SUMMARY_FILE,
    index=False
)

print("Interpretation summary saved:", SUMMARY_FILE)


# ------------------------------------------------------------
# 13. DISPLAY RESULTS
# ------------------------------------------------------------

print("\n13. ENGAGEMENT LEVEL DISTRIBUTION")

print(
    df["engagement_level"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\n14. EVIDENCE SUFFICIENCY DISTRIBUTION")

print(
    df["evidence_sufficiency"]
    .value_counts()
    .to_string()
)

print("\n15. ENGAGEMENT PATTERN DISTRIBUTION")

print(
    df["engagement_pattern"]
    .value_counts()
    .to_string()
)

print("\n16. SAMPLE EXPLAINABLE LEARNER PROFILES")

print(
    profiles[
        [
            "unified_learner_id",
            "lei_score",
            "engagement_level",
            "evidence_sufficiency",
            "engagement_pattern",
            "explainable_interpretation"
        ]
    ].head(10).to_string(index=False)
)


# ------------------------------------------------------------
# 14. FINAL OUTPUT VALIDATION
# ------------------------------------------------------------

print("\n17. FINAL OUTPUT VALIDATION")

saved_profiles = pd.read_csv(OUTPUT_FILE)
saved_summary = pd.read_csv(SUMMARY_FILE)

assert len(saved_profiles) == len(df), (
    "Profile output row count does not match processed data."
)

assert saved_profiles["unified_learner_id"].is_unique, (
    "Duplicate learner context IDs found in profile output."
)

assert saved_profiles["lei_score"].between(0, 100).all(), (
    "Invalid LEI scores found in output."
)

print("Saved learner profiles:", saved_profiles.shape)
print("Saved interpretation summary:", saved_summary.shape)
print("Unique learner contexts:", saved_profiles[
    "unified_learner_id"
].nunique())

print("\nLEI INTERPRETATION LAYER COMPLETED SUCCESSFULLY")
print("=" * 75)
