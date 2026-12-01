import pandas as pd
from pathlib import Path

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

print("\n" + "=" * 65)
print("UALIF - END-TO-END IMPLEMENTATION VALIDATION")
print("=" * 65)

# --------------------------------------------------
# EXPECTED IMPLEMENTATION ARTIFACTS
# --------------------------------------------------

artifacts = {
    "Unified Learner Profile":
        "unified_learner_profile.csv",

    "Digital Learning Passport":
        "digital_learning_passport.csv",

    "LPI Analysis":
        "lpi_method_comparison.csv",

    "LPrI Analysis":
        "lpri_candidate_model_scores.csv",

    "LEI Analysis":
        "lei_interpreted_profiles.csv",

    "LCI Analysis":
        "lci_interpreted_profiles.csv",

    "Integrated Intelligence":
        "unified_learner_intelligence.csv",

    "XAI Explanations":
        "ualif_xai_explanations.csv",

    "Learner Recommendations":
        "ualif_learner_recommendations.csv",

    "Recommendation Details":
        "ualif_recommendation_details.csv"
}

# --------------------------------------------------
# 1. FILE EXISTENCE VALIDATION
# --------------------------------------------------

print("\n1. IMPLEMENTATION ARTIFACT VALIDATION")
print("-" * 65)

loaded_data = {}
missing_files = []

for component, filename in artifacts.items():

    file_path = PROCESSED_PATH / filename

    if file_path.exists():

        try:
            df = pd.read_csv(file_path)
            loaded_data[component] = df

            print(
                f"[PASS] {component:<30} "
                f"Rows: {len(df):,} | Columns: {len(df.columns)}"
            )

        except Exception as error:

            print(f"[ERROR] {component}: {error}")

    else:

        missing_files.append(filename)
        print(f"[MISSING] {component}: {filename}")


# --------------------------------------------------
# 2. INTEGRATED DATASET VALIDATION
# --------------------------------------------------

print("\n2. INTEGRATED LEARNER DATASET VALIDATION")
print("-" * 65)

integrated = loaded_data.get("Integrated Intelligence")

if integrated is not None:

    print("Total learner contexts:", len(integrated))

    if "unified_learner_id" in integrated.columns:

        unique_ids = integrated["unified_learner_id"].nunique()
        duplicate_ids = integrated["unified_learner_id"].duplicated().sum()

        print("Unique learner-context IDs:", unique_ids)
        print("Duplicate IDs:", duplicate_ids)

        print(
            "[PASS] Unique learner-context validation"
            if duplicate_ids == 0
            else "[FAIL] Duplicate learner-context IDs detected"
        )

    else:

        print("[FAIL] unified_learner_id column missing")


# --------------------------------------------------
# 3. INDEX COVERAGE VALIDATION
# --------------------------------------------------

print("\n3. LEARNING INDEX COVERAGE")
print("-" * 65)

index_columns = [
    "LPI_score",
    "LPrI_score",
    "LEI_score",
    "LCI_score"
]

if integrated is not None:

    for column in index_columns:

        if column in integrated.columns:

            available = integrated[column].notna().sum()
            unavailable = integrated[column].isna().sum()

            coverage = (
                available / len(integrated) * 100
                if len(integrated) > 0 else 0
            )

            print(f"\n{column}")
            print("Available:", f"{available:,}")
            print("Unavailable:", f"{unavailable:,}")
            print("Coverage:", f"{coverage:.2f}%")

        else:

            print(f"[WARNING] {column} not found")


# --------------------------------------------------
# 4. INDEX SCORE RANGE VALIDATION
# --------------------------------------------------

print("\n4. INDEX SCORE RANGE VALIDATION")
print("-" * 65)

if integrated is not None:

    for column in index_columns:

        if column in integrated.columns:

            scores = integrated[column].dropna()

            if len(scores) == 0:
                print(f"[WARNING] {column}: No available scores")
                continue

            minimum = scores.min()
            maximum = scores.max()

            valid_range = (
                scores.between(0, 100).all()
            )

            print(
                f"{column}: Min={minimum:.2f}, "
                f"Max={maximum:.2f}"
            )

            print(
                "[PASS] Scores within 0-100 range"
                if valid_range
                else "[FAIL] Scores outside expected range"
            )


# --------------------------------------------------
# 5. XAI VALIDATION
# --------------------------------------------------

print("\n5. EXPLAINABLE AI COMPONENT VALIDATION")
print("-" * 65)

xai = loaded_data.get("XAI Explanations")

if xai is not None:

    print("XAI records:", f"{len(xai):,}")

    if "unified_learner_id" in xai.columns:

        print(
            "Unique learner contexts:",
            xai["unified_learner_id"].nunique()
        )

        print(
            "[PASS] XAI learner-context identifiers available"
        )

    else:

        print("[FAIL] XAI learner identifier missing")


# --------------------------------------------------
# 6. RECOMMENDATION ENGINE VALIDATION
# --------------------------------------------------

print("\n6. RECOMMENDATION ENGINE VALIDATION")
print("-" * 65)

recommendations = loaded_data.get("Recommendation Details")

if recommendations is not None:

    print(
        "Recommendation records:",
        f"{len(recommendations):,}"
    )

    if "unified_learner_id" in recommendations.columns:

        print(
            "Learner contexts covered:",
            recommendations["unified_learner_id"].nunique()
        )

    if "priority" in recommendations.columns:

        print("\nPriority distribution:")
        print(
            recommendations["priority"]
            .value_counts(dropna=False)
        )

    if "category" in recommendations.columns:

        print("\nRecommendation categories:")
        print(
            recommendations["category"]
            .value_counts(dropna=False)
        )


# --------------------------------------------------
# 7. MISSING FILE SUMMARY
# --------------------------------------------------

print("\n7. FINAL VALIDATION SUMMARY")
print("-" * 65)

print("Expected artifacts:", len(artifacts))
print("Successfully loaded:", len(loaded_data))
print("Missing artifacts:", len(missing_files))

if missing_files:

    print("\nFiles requiring attention:")

    for filename in missing_files:
        print("-", filename)

else:

    print("\n[PASS] All expected implementation artifacts found.")

print("\n" + "=" * 65)
print("UALIF VALIDATION EXECUTION COMPLETED")
print("=" * 65)
