import pandas as pd
from pathlib import Path

# --------------------------------------------------
# UALIF - ASSESSMENT MISSING VALUE ANALYSIS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "dataset" / "raw" / "oulad"

print("=" * 65)
print("UALIF - ASSESSMENT MISSING VALUE ANALYSIS")
print("=" * 65)

# Load complete datasets

student_assessment = pd.read_csv(
    DATASET_PATH / "studentAssessment.csv"
)

assessments = pd.read_csv(
    DATASET_PATH / "assessments.csv"
)

# Identify missing scores

missing_scores = student_assessment[
    student_assessment["score"].isnull()
].copy()

print("\nTotal Missing Assessment Scores:",
      len(missing_scores))

# --------------------------------------------------
# 1. JOIN ASSESSMENT DETAILS
# --------------------------------------------------

missing_details = missing_scores.merge(
    assessments,
    on="id_assessment",
    how="left",
    validate="many_to_one"
)

print("\n1. MISSING SCORES BY ASSESSMENT TYPE")

print(
    missing_details["assessment_type"].value_counts(
        dropna=False
    )
)

# --------------------------------------------------
# 2. MISSING SCORES BY COURSE
# --------------------------------------------------

print("\n2. MISSING SCORES BY COURSE")

print(
    missing_details.groupby(
        ["code_module", "code_presentation"],
        dropna=False
    ).size()
)

# --------------------------------------------------
# 3. MISSING SCORES BY BANKED STATUS
# --------------------------------------------------

print("\n3. MISSING SCORES BY BANKED STATUS")

print(
    missing_details["is_banked"].value_counts(
        dropna=False
    )
)

# --------------------------------------------------
# 4. ASSESSMENT TYPE DISTRIBUTION
# --------------------------------------------------

print("\n4. OVERALL ASSESSMENT TYPE DISTRIBUTION")

print(
    assessments["assessment_type"].value_counts()
)

# --------------------------------------------------
# 5. SAVE INVESTIGATION RESULTS
# --------------------------------------------------

output_path = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "missing_assessment_records.csv"
)

missing_details.to_csv(output_path, index=False)

print("\nInvestigation records saved to:")
print(output_path)

print("\n" + "=" * 65)
print("ASSESSMENT ANALYSIS COMPLETED")
print("=" * 65)