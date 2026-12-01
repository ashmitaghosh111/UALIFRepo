import pandas as pd
from pathlib import Path

# --------------------------------------------------
# UALIF - MISSING VALUE INVESTIGATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "dataset" / "raw" / "oulad"

print("=" * 65)
print("       UALIF - MISSING VALUE INVESTIGATION")
print("=" * 65)

# Load datasets

student_info = pd.read_csv(
    DATASET_PATH / "studentInfo.csv"
)

student_assessment = pd.read_csv(
    DATASET_PATH / "studentAssessment.csv"
)

# --------------------------------------------------
# 1. MISSING VALUE PERCENTAGE
# --------------------------------------------------

print("\n1. STUDENT INFORMATION MISSING VALUES")

missing_info = pd.DataFrame({
    "Missing Count": student_info.isnull().sum(),
    "Missing Percentage": (
        student_info.isnull().mean() * 100
    ).round(2)
})

print(missing_info[missing_info["Missing Count"] > 0])


# --------------------------------------------------
# 2. ASSESSMENT MISSING VALUES
# --------------------------------------------------

print("\n2. ASSESSMENT MISSING VALUES")

missing_assessment = pd.DataFrame({
    "Missing Count": student_assessment.isnull().sum(),
    "Missing Percentage": (
        student_assessment.isnull().mean() * 100
    ).round(2)
})

print(
    missing_assessment[
        missing_assessment["Missing Count"] > 0
    ]
)


# --------------------------------------------------
# 3. INVESTIGATE MISSING ASSESSMENT SCORES
# --------------------------------------------------

print("\n3. MISSING ASSESSMENT SCORE RECORDS")

missing_scores = student_assessment[
    student_assessment["score"].isnull()
]

print("\nTotal Missing Scores:", len(missing_scores))

print("\nSample Missing Score Records:")

print(missing_scores.head(10))


# --------------------------------------------------
# 4. CHECK BANKED STATUS
# --------------------------------------------------

print("\n4. BANKED STATUS OF MISSING SCORES")

print(
    missing_scores["is_banked"].value_counts(
        dropna=False
    )
)


# --------------------------------------------------
# 5. CHECK ASSESSMENT SCORE DISTRIBUTION
# --------------------------------------------------

print("\n5. VALID ASSESSMENT SCORE STATISTICS")

print(
    student_assessment["score"].describe()
)


# --------------------------------------------------
# 6. FINAL REPORT
# --------------------------------------------------

print("\n" + "=" * 65)

print("MISSING VALUE INVESTIGATION COMPLETED")

print("=" * 65)