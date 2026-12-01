import pandas as pd
import numpy as np
from pathlib import Path

# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH / "lci_learner_scores.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lci_interpreted_profiles.csv"
)

SUMMARY_FILE = (
    PROCESSED_PATH / "lci_interpretation_summary.csv"
)

# ==================================================
# 2. LOAD LCI DATA
# ==================================================

print("\n======================================")
print("LCI INTERPRETATION LAYER")
print("======================================")

print("\nLoading LCI learner scores...")

df = pd.read_csv(INPUT_FILE)

print("Input dataset dimensions:", df.shape)

# ==================================================
# 3. VALIDATE REQUIRED COLUMNS
# ==================================================

required_columns = [
    "unified_learner_id",
    "code_module",
    "code_presentation",
    "LCI_score",
    "lci_evidence_status",
    "relative_performance_stability",
    "temporal_performance_stability"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# ==================================================
# 4. CONVERT NUMERIC VALUES
# ==================================================

df["LCI_score"] = pd.to_numeric(
    df["LCI_score"],
    errors="coerce"
)

df["relative_performance_stability"] = pd.to_numeric(
    df["relative_performance_stability"],
    errors="coerce"
)

df["temporal_performance_stability"] = pd.to_numeric(
    df["temporal_performance_stability"],
    errors="coerce"
)

# ==================================================
# 5. VALIDATE LCI SCORES
# ==================================================

valid_scores = df["LCI_score"].dropna()

if not valid_scores.between(0, 100).all():
    raise ValueError(
        "LCI scores must remain between 0 and 100."
    )

# ==================================================
# 6. DEFINE INTERPRETATION BANDS
# ==================================================

print("\nAssigning LCI interpretation bands...")

def assign_lci_band(score):

    if pd.isna(score):
        return "NOT_ASSESSED"

    elif score <= 25:
        return "LOW_RELATIVE_STABILITY"

    elif score <= 50:
        return "DEVELOPING_RELATIVE_STABILITY"

    elif score <= 75:
        return "GOOD_RELATIVE_STABILITY"

    else:
        return "HIGH_RELATIVE_STABILITY"


df["LCI_interpretation"] = (
    df["LCI_score"]
    .apply(assign_lci_band)
)

# ==================================================
# 7. GENERATE INTERPRETATION STATEMENTS
# ==================================================

print("\nGenerating learner interpretation statements...")

def generate_interpretation(row):

    score = row["LCI_score"]

    if pd.isna(score):

        return (
            "LCI could not be calculated because "
            "sufficient evidence was not available "
            "for both stability components."
        )

    relative = row["relative_performance_stability"]

    temporal = row["temporal_performance_stability"]

    band = row["LCI_interpretation"]

    if band == "LOW_RELATIVE_STABILITY":

        overall = (
            "The learner demonstrates relatively low "
            "stability in observed assessment performance "
            "compared with the cohort."
        )

    elif band == "DEVELOPING_RELATIVE_STABILITY":

        overall = (
            "The learner demonstrates developing "
            "stability in observed assessment performance "
            "compared with the cohort."
        )

    elif band == "GOOD_RELATIVE_STABILITY":

        overall = (
            "The learner demonstrates comparatively good "
            "stability in observed assessment performance "
            "compared with the cohort."
        )

    else:

        overall = (
            "The learner demonstrates comparatively high "
            "stability in observed assessment performance "
            "compared with the cohort."
        )

    if relative > temporal:

        component_note = (
            "Relative performance stability contributes "
            "more strongly to the learner's LCI score."
        )

    elif temporal > relative:

        component_note = (
            "Temporal performance stability contributes "
            "more strongly to the learner's LCI score."
        )

    else:

        component_note = (
            "Both stability components contribute equally "
            "to the learner's LCI score."
        )

    limitation = (
        " This index measures relative stability patterns, "
        "not academic achievement, mastery, or learning "
        "effectiveness."
    )

    return (
        overall + " " + component_note + limitation
    )


df["LCI_interpretation_statement"] = df.apply(
    generate_interpretation,
    axis=1
)

# ==================================================
# 8. CREATE COMPONENT INTERPRETATIONS
# ==================================================

def interpret_component(value):

    if pd.isna(value):
        return "INSUFFICIENT_EVIDENCE"

    elif value <= 25:
        return "LOW_RELATIVE_STABILITY"

    elif value <= 50:
        return "DEVELOPING_RELATIVE_STABILITY"

    elif value <= 75:
        return "GOOD_RELATIVE_STABILITY"

    else:
        return "HIGH_RELATIVE_STABILITY"


df["relative_stability_band"] = (
    df["relative_performance_stability"]
    .apply(interpret_component)
)

df["temporal_stability_band"] = (
    df["temporal_performance_stability"]
    .apply(interpret_component)
)

# ==================================================
# 9. CREATE DASHBOARD-READY STATUS
# ==================================================

df["dashboard_status"] = np.where(
    df["LCI_score"].notna(),
    "LCI_AVAILABLE",
    "EVIDENCE_REQUIRED"
)

# ==================================================
# 10. GENERATE SUMMARY
# ==================================================

print("\nGenerating interpretation summary...")

band_summary = (
    df.groupby("LCI_interpretation", dropna=False)
    .agg(
        learner_contexts=(
            "unified_learner_id", "count"
        ),
        mean_lci_score=(
            "LCI_score", "mean"
        ),
        median_lci_score=(
            "LCI_score", "median"
        )
    )
    .reset_index()
)

band_summary["percentage"] = (
    band_summary["learner_contexts"]
    / len(df)
    * 100
)

# ==================================================
# 11. EVIDENCE STATUS SUMMARY
# ==================================================

evidence_summary = (
    df.groupby("lci_evidence_status")
    .agg(
        learner_contexts=(
            "unified_learner_id", "count"
        ),
        scored_contexts=(
            "LCI_score",
            lambda x: x.notna().sum()
        )
    )
    .reset_index()
)

evidence_summary["percentage"] = (
    evidence_summary["learner_contexts"]
    / len(df)
    * 100
)

# ==================================================
# 12. SAVE OUTPUTS
# ==================================================

print("\nSaving interpreted learner profiles...")

df.to_csv(
    OUTPUT_FILE,
    index=False
)

band_summary.to_csv(
    SUMMARY_FILE,
    index=False
)

evidence_summary.to_csv(
    PROCESSED_PATH / "lci_evidence_summary.csv",
    index=False
)

# ==================================================
# 13. DISPLAY RESULTS
# ==================================================

print("\n========== LCI INTERPRETATION SUMMARY ==========")

print(
    band_summary.round(3).to_string(index=False)
)

print("\n========== EVIDENCE SUMMARY ==========")

print(
    evidence_summary.round(3).to_string(index=False)
)

print("\n========== LCI SCORE STATISTICS ==========")

print(
    df["LCI_score"].describe().round(3)
)

print("\n========== SAMPLE INTERPRETATIONS ==========")

sample = df[
    df["LCI_score"].notna()
][
    [
        "unified_learner_id",
        "LCI_score",
        "LCI_interpretation",
        "LCI_interpretation_statement"
    ]
].head(5)

print(sample.to_string(index=False))

# ==================================================
# 14. OUTPUT FILES
# ==================================================

print("\nGenerated files:")
print(OUTPUT_FILE)
print(SUMMARY_FILE)
print(
    PROCESSED_PATH / "lci_evidence_summary.csv"
)

print("\n======================================")
print("LCI INTERPRETATION COMPLETED SUCCESSFULLY.")
print("======================================")