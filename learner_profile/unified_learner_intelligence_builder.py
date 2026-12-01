import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

OUTPUT_FILE = PROCESSED_PATH / "unified_learner_intelligence.csv"

SUMMARY_FILE = PROCESSED_PATH / "unified_learner_intelligence_summary.csv"


# --------------------------------------------------
# 2. LOAD DATASETS
# --------------------------------------------------

print("\nLoading UALIF datasets...")

ulp = pd.read_csv(
    PROCESSED_PATH / "unified_learner_profile.csv"
)

lpi = pd.read_csv(
    PROCESSED_PATH / "lpi_method_comparison.csv"
)

lpri = pd.read_csv(
    PROCESSED_PATH / "lpri_candidate_model_scores.csv"
)

lei = pd.read_csv(
    PROCESSED_PATH / "lei_interpreted_profiles.csv"
)

lci = pd.read_csv(
    PROCESSED_PATH / "lci_interpreted_profiles.csv"
)

print("All datasets loaded successfully.")

print("\nSource dataset sizes:")
print("ULP:", len(ulp))
print("LPI:", len(lpi))
print("LPrI:", len(lpri))
print("LEI:", len(lei))
print("LCI:", len(lci))


# --------------------------------------------------
# 3. VALIDATE LEARNER IDENTIFIERS
# --------------------------------------------------

datasets = {
    "ULP": ulp,
    "LPI": lpi,
    "LPrI": lpri,
    "LEI": lei,
    "LCI": lci
}

for name, df in datasets.items():

    if "unified_learner_id" not in df.columns:
        raise ValueError(
            f"{name} does not contain unified_learner_id"
        )

    if df["unified_learner_id"].isna().any():
        raise ValueError(
            f"{name} contains missing learner identifiers"
        )

    if df["unified_learner_id"].duplicated().any():
        raise ValueError(
            f"{name} contains duplicate learner identifiers"
        )

print("\nLearner identifier validation successful.")


# --------------------------------------------------
# 4. SELECT INDEX ATTRIBUTES
# --------------------------------------------------

lpi_selected = lpi[
    [
        "unified_learner_id",
        "relative_performance_average"
    ]
].copy()

lpi_selected = lpi_selected.rename(
    columns={
        "relative_performance_average": "LPI_score"
    }
)


lpri_selected = lpri[
    [
        "unified_learner_id",
        "equal_weight_lpri",
        "distinct_dates",
        "total_assessments",
        "evidence_status"
    ]
].copy()

lpri_selected = lpri_selected.rename(
    columns={
        "equal_weight_lpri": "LPrI_score",
        "evidence_status": "LPrI_source_evidence_status"
    }
)


lei_selected = lei[
    [
        "unified_learner_id",
        "lei_score",
        "engagement_level",
        "evidence_sufficiency",
        "engagement_pattern",
        "explainable_interpretation",
        "interpretation_limitations"
    ]
].copy()

lei_selected = lei_selected.rename(
    columns={
        "lei_score": "LEI_score",
        "engagement_level": "LEI_interpretation",
        "evidence_sufficiency": "LEI_evidence_sufficiency",
        "engagement_pattern": "LEI_engagement_pattern",
        "explainable_interpretation": "LEI_explanation",
        "interpretation_limitations": "LEI_limitations"
    }
)


lci_selected = lci[
    [
        "unified_learner_id",
        "LCI_score",
        "lci_evidence_status",
        "LCI_interpretation",
        "LCI_interpretation_statement",
        "dashboard_status"
    ]
].copy()

lci_selected = lci_selected.rename(
    columns={
        "lci_evidence_status": "LCI_evidence_status",
        "LCI_interpretation_statement": "LCI_explanation",
        "dashboard_status": "LCI_dashboard_status"
    }
)


# --------------------------------------------------
# 5. BUILD UNIFIED LEARNER INTELLIGENCE PROFILE
# --------------------------------------------------

print("\nBuilding unified learner intelligence profile...")

# ULP is the master dataset.
# Left joins preserve all learner-course contexts.

unified = ulp.copy()

unified = unified.merge(
    lpi_selected,
    on="unified_learner_id",
    how="left",
    validate="one_to_one"
)

unified = unified.merge(
    lpri_selected,
    on="unified_learner_id",
    how="left",
    validate="one_to_one"
)

unified = unified.merge(
    lei_selected,
    on="unified_learner_id",
    how="left",
    validate="one_to_one"
)

unified = unified.merge(
    lci_selected,
    on="unified_learner_id",
    how="left",
    validate="one_to_one"
)


# --------------------------------------------------
# 6. GENERATE INDEX EVIDENCE STATUS
# --------------------------------------------------

unified["LPI_evidence_status"] = unified[
    "LPI_score"
].notna().map({
    True: "AVAILABLE",
    False: "INSUFFICIENT_EVIDENCE"
})


unified["LPrI_evidence_status"] = unified[
    "LPrI_score"
].notna().map({
    True: "AVAILABLE",
    False: "INSUFFICIENT_EVIDENCE"
})


unified["LEI_evidence_status"] = unified[
    "LEI_score"
].notna().map({
    True: "AVAILABLE",
    False: "NO_VLE_ENGAGEMENT_RECORD"
})


# --------------------------------------------------
# 7. CALCULATE OVERALL INDEX AVAILABILITY
# --------------------------------------------------

index_columns = [
    "LPI_score",
    "LPrI_score",
    "LEI_score",
    "LCI_score"
]

unified["available_index_count"] = (
    unified[index_columns].notna().sum(axis=1)
)

unified["index_evidence_status"] = unified[
    "available_index_count"
].map({
    0: "NO_INDEX_AVAILABLE",
    1: "ONE_INDEX_AVAILABLE",
    2: "TWO_INDICES_AVAILABLE",
    3: "THREE_INDICES_AVAILABLE",
    4: "ALL_INDICES_AVAILABLE"
})


# --------------------------------------------------
# 8. DATA QUALITY VALIDATION
# --------------------------------------------------

print("\nPerforming final validation...")

if len(unified) != len(ulp):
    raise ValueError(
        "Record count changed during integration."
    )

if unified["unified_learner_id"].duplicated().any():
    raise ValueError(
        "Duplicate learner identifiers found after integration."
    )

for column in index_columns:

    invalid = (
        unified[column].notna()
        & ~unified[column].between(0, 100)
    )

    if invalid.any():
        raise ValueError(
            f"{column} contains values outside 0-100."
        )

print("Record count preserved:", len(unified))
print("Duplicate identifiers:", unified[
    "unified_learner_id"
].duplicated().sum())


# --------------------------------------------------
# 9. GENERATE SUMMARY REPORT
# --------------------------------------------------

summary_rows = []

for column in index_columns:

    summary_rows.append({
        "index": column,
        "available_records": unified[column].notna().sum(),
        "missing_records": unified[column].isna().sum(),
        "coverage_percentage": round(
            unified[column].notna().mean() * 100, 2
        ),
        "mean_score": round(
            unified[column].mean(), 2
        ),
        "median_score": round(
            unified[column].median(), 2
        )
    })


summary = pd.DataFrame(summary_rows)


# Overall evidence availability

availability_summary = (
    unified["index_evidence_status"]
    .value_counts()
    .rename_axis("evidence_status")
    .reset_index(name="learner_context_count")
)

availability_summary["percentage"] = (
    availability_summary["learner_context_count"]
    / len(unified) * 100
).round(2)


# --------------------------------------------------
# 10. SAVE OUTPUTS
# --------------------------------------------------

unified.to_csv(
    OUTPUT_FILE,
    index=False
)

summary.to_csv(
    SUMMARY_FILE,
    index=False
)

availability_file = (
    PROCESSED_PATH /
    "unified_learner_index_availability.csv"
)

availability_summary.to_csv(
    availability_file,
    index=False
)


# --------------------------------------------------
# 11. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("UALIF UNIFIED LEARNER INTELLIGENCE INTEGRATION COMPLETED")
print("=" * 65)

print("\nIntegrated dataset shape:")
print(unified.shape)

print("\nIndex coverage:")
print(summary.to_string(index=False))

print("\nOverall index evidence availability:")
print(availability_summary.to_string(index=False))

print("\nGenerated files:")
print(OUTPUT_FILE)
print(SUMMARY_FILE)
print(availability_file)

print("\nUALIF integration layer completed successfully.")
