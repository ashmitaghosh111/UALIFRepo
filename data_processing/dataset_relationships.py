import pandas as pd
from pathlib import Path

# --------------------------------------------------
# UALIF - DATASET RELATIONSHIP ANALYSIS
# --------------------------------------------------

# Automatically identify the main UALIF project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Original OULAD dataset location
DATASET_PATH = PROJECT_ROOT / "dataset" / "raw" / "oulad"

print("=" * 65)
print("       UALIF - DATASET RELATIONSHIP ANALYSIS")
print("=" * 65)

# Verify dataset directory
if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset directory not found: {DATASET_PATH}"
    )

# Load OULAD datasets
student_info = pd.read_csv(
    DATASET_PATH / "studentInfo.csv",
    nrows=1000
)

student_assessment = pd.read_csv(
    DATASET_PATH / "studentAssessment.csv",
    nrows=1000
)

assessments = pd.read_csv(
    DATASET_PATH / "assessments.csv"
)

student_vle = pd.read_csv(
    DATASET_PATH / "studentVle.csv",
    nrows=1000
)

vle = pd.read_csv(
    DATASET_PATH / "vle.csv"
)

student_registration = pd.read_csv(
    DATASET_PATH / "studentRegistration.csv",
    nrows=1000
)

courses = pd.read_csv(
    DATASET_PATH / "courses.csv"
)

# Display dataset information
print("\n1. STUDENT INFORMATION")
print(student_info.head())

print("\n2. STUDENT ASSESSMENT")
print(student_assessment.head())

print("\n3. ASSESSMENT DETAILS")
print(assessments.head())

print("\n4. STUDENT VLE ACTIVITY")
print(student_vle.head())

print("\n5. VLE RESOURCE DETAILS")
print(vle.head())

print("\n6. STUDENT REGISTRATION")
print(student_registration.head())

print("\n7. COURSE DETAILS")
print(courses.head())

# Check learner relationships
print("\n" + "=" * 65)
print("CHECKING LEARNER RELATIONSHIPS")
print("=" * 65)

print(
    "\nStudent IDs in Student Information:",
    student_info["id_student"].nunique()
)

print(
    "Student IDs in Assessment Sample:",
    student_assessment["id_student"].nunique()
)

print(
    "Student IDs in VLE Activity Sample:",
    student_vle["id_student"].nunique()
)

# Check assessment relationships
print(
    "\nUnique Assessment IDs:",
    assessments["id_assessment"].nunique()
)

print(
    "Assessment IDs in Student Assessment:",
    student_assessment["id_assessment"].nunique()
)

# Check course information
print("\nAvailable Courses:")
print(courses[["code_module", "code_presentation"]])

print("\n" + "=" * 65)
print("DATASET RELATIONSHIP ANALYSIS COMPLETED")
print("=" * 65)