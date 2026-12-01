import pandas as pd
from pathlib import Path

# --------------------------------------------------
# UALIF - COMPLETE DATASET STATISTICS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "dataset" / "raw" / "oulad"

print("=" * 65)
print("       UALIF - COMPLETE DATASET STATISTICS")
print("=" * 65)

# Load complete datasets (except large VLE activity table)

student_info = pd.read_csv(
    DATASET_PATH / "studentInfo.csv"
)

student_assessment = pd.read_csv(
    DATASET_PATH / "studentAssessment.csv"
)

assessments = pd.read_csv(
    DATASET_PATH / "assessments.csv"
)

vle = pd.read_csv(
    DATASET_PATH / "vle.csv"
)

student_registration = pd.read_csv(
    DATASET_PATH / "studentRegistration.csv"
)

courses = pd.read_csv(
    DATASET_PATH / "courses.csv"
)

# --------------------------------------------------
# 1. COMPLETE RECORD COUNTS
# --------------------------------------------------

print("\n1. TOTAL RECORD COUNTS")

print("Student Information:", len(student_info))

print("Student Assessments:", len(student_assessment))

print("Assessments:", len(assessments))

print("VLE Resources:", len(vle))

print("Student Registrations:", len(student_registration))

print("Courses:", len(courses))


# --------------------------------------------------
# 2. UNIQUE LEARNERS
# --------------------------------------------------

print("\n2. UNIQUE LEARNERS")

print(
    "Unique Learners:",
    student_info["id_student"].nunique()
)


# --------------------------------------------------
# 3. ASSESSMENT INFORMATION
# --------------------------------------------------

print("\n3. ASSESSMENT INFORMATION")

print(
    "Unique Assessment IDs:",
    assessments["id_assessment"].nunique()
)

print(
    "Assessment IDs in Student Records:",
    student_assessment["id_assessment"].nunique()
)


# --------------------------------------------------
# 4. COURSE INFORMATION
# --------------------------------------------------

print("\n4. COURSE INFORMATION")

print(
    courses[
        ["code_module", "code_presentation"]
    ].drop_duplicates()
)


# --------------------------------------------------
# 5. DATA QUALITY CHECK
# --------------------------------------------------

print("\n5. MISSING VALUES")

print(student_info.isnull().sum())

print("\nStudent Assessment Missing Values")

print(student_assessment.isnull().sum())


# --------------------------------------------------
# 6. DUPLICATE CHECK
# --------------------------------------------------

print("\n6. DUPLICATE RECORDS")

print(
    "Duplicate Student Information:",
    student_info.duplicated().sum()
)

print(
    "Duplicate Student Assessment:",
    student_assessment.duplicated().sum()
)


print("\n" + "=" * 65)
print("COMPLETE DATASET ANALYSIS FINISHED")
print("=" * 65)