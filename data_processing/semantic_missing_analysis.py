import pandas as pd
from pathlib import Path

# ==============================================
# UALIF - SEMANTIC MISSING VALUE ANALYSIS
# ==============================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "dataset" / "raw" / "oulad"

print("=" * 65)
print("UALIF - SEMANTIC MISSING VALUE ANALYSIS")
print("=" * 65)

# Load datasets

registration = pd.read_csv(
    DATASET_PATH / "studentRegistration.csv"
)

vle = pd.read_csv(
    DATASET_PATH / "vle.csv"
)

assessments = pd.read_csv(
    DATASET_PATH / "assessments.csv"
)


# ==============================================
# 1. REGISTRATION ANALYSIS
# ==============================================

print("\n1. REGISTRATION ANALYSIS")

print("\nMissing Registration Dates:")

missing_registration = registration[
    registration["date_registration"].isnull()
]

print(len(missing_registration))

print("\nMissing Unregistration Dates:")

missing_unregistration = registration[
    registration["date_unregistration"].isnull()
]

print(len(missing_unregistration))


# ==============================================
# 2. REGISTRATION STATUS
# ==============================================

print("\n2. REGISTRATION STATUS DISTRIBUTION")

registration["registration_status"] = (
    registration["date_unregistration"]
    .isna()
    .map({
        True: "NO_UNREGISTRATION_DATE",
        False: "UNREGISTERED"
    })
)

print(
    registration["registration_status"].value_counts()
)


# ==============================================
# 3. VLE RESOURCE ANALYSIS
# ==============================================

print("\n3. VLE RESOURCE ANALYSIS")

print("\nTotal VLE Resources:", len(vle))

print("\nMissing Week Range:")

missing_week_range = vle[
    vle["week_from"].isnull() |
    vle["week_to"].isnull()
]

print(len(missing_week_range))

print("\nMissing Week Range by Activity Type:")

print(
    missing_week_range["activity_type"].value_counts(
        dropna=False
    )
)


# ==============================================
# 4. ASSESSMENT DATE ANALYSIS
# ==============================================

print("\n4. ASSESSMENT DATE ANALYSIS")

missing_dates = assessments[
    assessments["date"].isnull()
]

print("Missing Assessment Dates:", len(missing_dates))

print("\nAssessment Types:")

print(
    missing_dates["assessment_type"].value_counts(
        dropna=False
    )
)


# ==============================================
# 5. FINAL REPORT
# ==============================================

print("\n" + "=" * 65)

print("SEMANTIC MISSING VALUE ANALYSIS COMPLETED")

print("=" * 65)