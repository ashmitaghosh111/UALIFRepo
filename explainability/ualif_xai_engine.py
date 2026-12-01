import pandas as pd
import numpy as np

from pathlib import Path


# ==========================================================
# 1. PATH CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

OUTPUT_FILE = PROCESSED_PATH / "ualif_xai_explanations.csv"

SUMMARY_FILE = PROCESSED_PATH / "ualif_xai_summary.csv"

VALIDATION_FILE = PROCESSED_PATH / "ualif_xai_component_validation.csv"


# ==========================================================
# 2. LOAD SOURCE DATASETS
# ==========================================================

print("\n============================================")
print("UALIF EXPLAINABLE AI ENGINE")
print("============================================")

print("\nLoading analytical datasets...")

ulp = pd.read_csv(
    PROCESSED_PATH / "unified_learner_intelligence.csv"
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

print("\nSource dataset records:")

print("Unified Learner Profile:", len(ulp))
print("LPI:", len(lpi))
print("LPrI:", len(lpri))
print("LEI:", len(lei))
print("LCI:", len(lci))


# ==========================================================
# 3. CHECK UNIQUE LEARNER IDENTIFIERS
# ==========================================================

print("\nChecking learner identifiers...")

source_datasets = {
    "ULP": ulp,
    "LPI": lpi,
    "LPrI": lpri,
    "LEI": lei,
    "LCI": lci
}

for name, dataset in source_datasets.items():

    if dataset["unified_learner_id"].duplicated().any():

        raise ValueError(
            f"Duplicate learner identifiers found in {name}."
        )

print("All source datasets have unique learner identifiers.")


# ==========================================================
# 4. SELECT REQUIRED COLUMNS
# ==========================================================

print("\nSelecting analytical evidence...")


# LPI: selected candidate score

lpi = lpi[
    [
        "unified_learner_id",
        "relative_performance_average"
    ]
]


# LPrI: progression evidence

lpri = lpri[
    [
        "unified_learner_id",
        "distinct_dates",
        "total_assessments",
        "net_progression_change",
        "improvement_percentage",
        "progression_percentile",
        "improvement_percentile",
        "equal_weight_lpri"
    ]
]


# LEI: engagement evidence

lei = lei[
    [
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
        "explainable_interpretation",
        "interpretation_limitations"
    ]
]


# LCI: stability evidence
#
# IMPORTANT:
# LCI_score is deliberately excluded here.
# It already exists in unified_learner_intelligence.csv.
# Including it again would create duplicate LCI_score columns.

lci = lci[
    [
        "unified_learner_id",
        "relative_performance_stability",
        "temporal_performance_stability",
        "relative_component_contribution",
        "temporal_component_contribution",
        "lci_evidence_status",
        "LCI_interpretation_statement"
    ]
]


# ==========================================================
# 5. PREPARE UNIFIED LEARNER DATA
# ==========================================================

print("\nPreparing unified learner intelligence...")

required_ulp_columns = [

    "unified_learner_id",
    "code_module",
    "code_presentation",

    "average_score",
    "available_scores",
    "score_availability_percentage",

    "LPI_score",
    "LPrI_score",
    "LEI_score",
    "LCI_score"

]

missing_columns = [

    col for col in required_ulp_columns
    if col not in ulp.columns

]

if missing_columns:

    raise ValueError(
        f"Missing ULP columns: {missing_columns}"
    )


xai_df = ulp[required_ulp_columns].copy()


# ==========================================================
# 6. MERGE INDEX EVIDENCE
# ==========================================================

print("\nMerging index evidence...")

xai_df = xai_df.merge(

    lpi,

    on="unified_learner_id",

    how="left",

    validate="one_to_one"

)


xai_df = xai_df.merge(

    lpri,

    on="unified_learner_id",

    how="left",

    validate="one_to_one"

)


xai_df = xai_df.merge(

    lei,

    on="unified_learner_id",

    how="left",

    validate="one_to_one"

)


xai_df = xai_df.merge(

    lci,

    on="unified_learner_id",

    how="left",

    validate="one_to_one"

)


print("Merged learner records:", len(xai_df))

print("Merged dataset shape:", xai_df.shape)


# ==========================================================
# 7. HELPER FUNCTIONS
# ==========================================================

def valid_number(value):

    return (

        pd.notna(value)

        and np.isfinite(value)

    )


def safe_value(value, decimals=2):

    if valid_number(value):

        return round(float(value), decimals)

    return None


# ==========================================================
# 8. LPI EXPLANATION
# ==========================================================

def explain_lpi(row):

    score = row["LPI_score"]

    if not valid_number(score):

        return (

            "LPI explanation unavailable because sufficient "
            "assessment evidence was not available."

        )

    average = row["average_score"]

    assessments = row["available_scores"]

    availability = row["score_availability_percentage"]

    explanation = (

        f"The learner's Learning Performance Index is "
        f"{score:.2f}. This score represents the learner's "
        f"relative assessment performance within the "
        f"module-presentation cohort."

    )

    if valid_number(average):

        explanation += (

            f" The observed average assessment score is "
            f"{average:.2f}."

        )

    if valid_number(assessments):

        explanation += (

            f" The learner has {int(assessments)} valid "
            f"scored assessment records."

        )

    if valid_number(availability):

        explanation += (

            f" Assessment score availability is "
            f"{availability:.2f}%."

        )

    explanation += (

        " The selected LPI candidate is based on relative "
        "assessment performance. It should not be interpreted "
        "as an absolute measure of mastery or learning effectiveness."

    )

    return explanation


# ==========================================================
# 9. LPrI EXPLANATION
# ==========================================================

def explain_lpri(row):

    score = row["LPrI_score"]

    if not valid_number(score):

        return (

            "LPrI explanation unavailable because the learner "
            "does not meet the required progression evidence criteria."

        )

    progression = row["net_progression_change"]

    improvement = row["improvement_percentage"]

    progression_percentile = row["progression_percentile"]

    improvement_percentile = row["improvement_percentile"]

    distinct_dates = row["distinct_dates"]

    if valid_number(progression):

        if progression > 0:

            direction = "positive net progression"

        elif progression < 0:

            direction = "negative net progression"

        else:

            direction = "unchanged net progression"

    else:

        direction = "an undetermined progression direction"


    if valid_number(improvement):

        if improvement > 50:

            frequency = (

                "improvement occurred more frequently "
                "than decline"

            )

        elif improvement < 50:

            frequency = (

                "decline occurred more frequently "
                "than improvement"

            )

        else:

            frequency = (

                "improvement and decline occurred "
                "with equal frequency"

            )

    else:

        frequency = (

            "improvement frequency could not be determined"

        )


    explanation = (

        f"The learner's Learning Progression Index is "
        f"{score:.2f}. The observed assessment chronology "
        f"indicates {direction}. Across assessment-date "
        f"transitions, {frequency}."

    )


    if valid_number(progression_percentile):

        explanation += (

            f" The normalized net progression component "
            f"is {progression_percentile:.2f}."

        )


    if valid_number(improvement_percentile):

        explanation += (

            f" The normalized improvement-frequency "
            f"component is {improvement_percentile:.2f}."

        )


    if valid_number(distinct_dates):

        explanation += (

            f" The analysis considers {int(distinct_dates)} "
            f"distinct assessment dates."

        )


    explanation += (

        " LPrI represents observed relative progression "
        "patterns and does not establish future learning outcomes."

    )

    return explanation


# ==========================================================
# 10. LEI EXPLANATION
# ==========================================================

def explain_lei(row):

    score = row["LEI_score"]

    if not valid_number(score):

        return (

            "LEI explanation unavailable because usable "
            "VLE engagement evidence was not available."

        )


    volume = row["engagement_volume"]

    breadth = row["activity_breadth"]

    evenness = row["activity_evenness"]


    if not all(

        valid_number(value)

        for value in [volume, breadth, evenness]

    ):

        return (

            "LEI score is available, but complete component "
            "evidence is unavailable for detailed explanation."

        )


    # LEI uses equal weights of one-third.

    volume_contribution = volume / 3

    breadth_contribution = breadth / 3

    evenness_contribution = evenness / 3


    explanation = (

        f"The learner's Learning Engagement Index is "
        f"{score:.2f}. The index uses three equally weighted "
        f"components. Engagement volume contributes "
        f"{volume_contribution:.2f} points, activity breadth "
        f"contributes {breadth_contribution:.2f} points, "
        f"and activity evenness contributes "
        f"{evenness_contribution:.2f} points."

    )


    explanation += (

        f" The underlying component scores are "
        f"{volume:.2f}, {breadth:.2f}, and {evenness:.2f}, "
        f"respectively."

    )


    interactions = row["total_activity_interactions"]

    activity_types = row["total_activity_types"]


    if valid_number(interactions) and valid_number(activity_types):

        explanation += (

            f" The learner recorded {int(interactions)} "
            f"platform interactions across "
            f"{int(activity_types)} activity types."

        )


    explanation += (

        " LEI represents recorded digital engagement patterns. "
        "Clickstream interactions do not directly establish "
        "attention, comprehension, or learning effectiveness."

    )

    return explanation


# ==========================================================
# 11. LCI EXPLANATION
# ==========================================================

def explain_lci(row):

    # Use LCI_score from the unified learner dataset.

    score = row["LCI_score"]

    if not valid_number(score):

        return (

            "LCI explanation unavailable because both required "
            "stability components were not available."

        )


    relative = row["relative_performance_stability"]

    temporal = row["temporal_performance_stability"]

    relative_contribution = row["relative_component_contribution"]

    temporal_contribution = row["temporal_component_contribution"]


    if not all(

        valid_number(value)

        for value in [

            relative,

            temporal,

            relative_contribution,

            temporal_contribution

        ]

    ):

        return (

            "LCI score is available, but complete component "
            "evidence is unavailable for detailed explanation."

        )


    explanation = (

        f"The learner's Learning Consistency Index is "
        f"{score:.2f}. Relative performance stability "
        f"contributes {relative_contribution:.2f} points, "
        f"while temporal performance stability contributes "
        f"{temporal_contribution:.2f} points."

    )


    explanation += (

        f" The underlying normalized component scores are "
        f"{relative:.2f} and {temporal:.2f}, respectively."

    )


    if relative_contribution > temporal_contribution:

        explanation += (

            " Relative performance stability contributes "
            "more strongly to the final index."

        )

    elif temporal_contribution > relative_contribution:

        explanation += (

            " Temporal performance stability contributes "
            "more strongly to the final index."

        )

    else:

        explanation += (

            " Both components contribute equally "
            "to the final index."

        )


    explanation += (

        " LCI represents relative stability in observed "
        "assessment performance, not academic achievement, "
        "mastery, or learning effectiveness."

    )

    return explanation


# ==========================================================
# 12. GENERATE INDEX EXPLANATIONS
# ==========================================================

print("\nGenerating index explanations...")

xai_df["LPI_explanation"] = xai_df.apply(

    explain_lpi,

    axis=1

)


xai_df["LPrI_explanation"] = xai_df.apply(

    explain_lpri,

    axis=1

)


xai_df["LEI_explanation_XAI"] = xai_df.apply(

    explain_lei,

    axis=1

)


xai_df["LCI_explanation_XAI"] = xai_df.apply(

    explain_lci,

    axis=1

)


# ==========================================================
# 13. GENERATE UNIFIED LEARNER EXPLANATION
# ==========================================================

print("\nGenerating unified learner explanations...")


def generate_unified_explanation(row):

    explanations = []

    explanation_columns = [

        "LPI_explanation",

        "LPrI_explanation",

        "LEI_explanation_XAI",

        "LCI_explanation_XAI"

    ]


    for column in explanation_columns:

        value = row[column]

        if isinstance(value, str) and value:

            explanations.append(value)


    return " ".join(explanations)


xai_df["UALIF_unified_explanation"] = xai_df.apply(

    generate_unified_explanation,

    axis=1

)


# ==========================================================
# 14. EXPLANATION AVAILABILITY STATUS
# ==========================================================

print("\nDetermining explanation availability...")


def explanation_status(row):

    available = sum([

        valid_number(row["LPI_score"]),

        valid_number(row["LPrI_score"]),

        valid_number(row["LEI_score"]),

        valid_number(row["LCI_score"])

    ])


    if available == 4:

        return "ALL_FOUR_INDEXES_AVAILABLE"


    elif available > 0:

        return "PARTIAL_INDEX_AVAILABILITY"


    return "NO_INDEX_AVAILABLE"


xai_df["XAI_explanation_status"] = xai_df.apply(

    explanation_status,

    axis=1

)


# ==========================================================
# 15. COMPONENT CONTRIBUTION VALIDATION
# ==========================================================

print("\nValidating component contributions...")


# LEI component reconciliation.

xai_df["LEI_reconstructed_score"] = (

    xai_df["engagement_volume"] / 3

    + xai_df["activity_breadth"] / 3

    + xai_df["activity_evenness"] / 3

)


xai_df["LEI_reconciliation_difference"] = (

    xai_df["LEI_score"]

    - xai_df["LEI_reconstructed_score"]

)


# LCI component reconciliation.

xai_df["LCI_reconstructed_score"] = (

    xai_df["relative_component_contribution"]

    + xai_df["temporal_component_contribution"]

)


xai_df["LCI_reconciliation_difference"] = (

    xai_df["LCI_score"]

    - xai_df["LCI_reconstructed_score"]

)


# Validate only records with complete component evidence.

lei_valid = xai_df[

    xai_df["LEI_score"].notna()

    & xai_df["LEI_reconstructed_score"].notna()

]


lci_valid = xai_df[

    xai_df["LCI_score"].notna()

    & xai_df["LCI_reconstructed_score"].notna()

]


lei_max_difference = (

    lei_valid["LEI_reconciliation_difference"]

    .abs()

    .max()

)


lci_max_difference = (

    lci_valid["LCI_reconciliation_difference"]

    .abs()

    .max()

)


print("\nLEI component validation:")

print("Validated records:", len(lei_valid))

print("Maximum reconciliation difference:", lei_max_difference)


print("\nLCI component validation:")

print("Validated records:", len(lci_valid))

print("Maximum reconciliation difference:", lci_max_difference)


# ==========================================================
# 16. CREATE COMPONENT VALIDATION REPORT
# ==========================================================

validation_summary = pd.DataFrame({

    "index": [

        "LEI",

        "LCI"

    ],

    "validated_records": [

        len(lei_valid),

        len(lci_valid)

    ],

    "maximum_reconciliation_difference": [

        lei_max_difference,

        lci_max_difference

    ],

    "validation_status": [

        (

            "PASSED"

            if len(lei_valid) > 0

            and lei_max_difference < 0.000001

            else "REVIEW_REQUIRED"

        ),

        (

            "PASSED"

            if len(lci_valid) > 0

            and lci_max_difference < 0.000001

            else "REVIEW_REQUIRED"

        )

    ]

})


validation_summary.to_csv(

    VALIDATION_FILE,

    index=False

)


# ==========================================================
# 17. OUTPUT VALIDATION
# ==========================================================

print("\nChecking final XAI dataset...")

assert xai_df["unified_learner_id"].is_unique

assert len(xai_df) == len(ulp)

assert xai_df[

    [

        "LPI_explanation",

        "LPrI_explanation",

        "LEI_explanation_XAI",

        "LCI_explanation_XAI"

    ]

].notna().all().all()


# ==========================================================
# 18. SAVE EXPLANATION DATASET
# ==========================================================

xai_df.to_csv(

    OUTPUT_FILE,

    index=False

)


# ==========================================================
# 19. GENERATE XAI SUMMARY
# ==========================================================

summary = pd.DataFrame({

    "metric": [

        "Total learner contexts",

        "LPI scores available",

        "LPrI scores available",

        "LEI scores available",

        "LCI scores available",

        "All four indices available",

        "Partial index availability",

        "No index available"

    ],

    "value": [

        len(xai_df),

        xai_df["LPI_score"].notna().sum(),

        xai_df["LPrI_score"].notna().sum(),

        xai_df["LEI_score"].notna().sum(),

        xai_df["LCI_score"].notna().sum(),

        (

            xai_df[

                [

                    "LPI_score",

                    "LPrI_score",

                    "LEI_score",

                    "LCI_score"

                ]

            ]

            .notna()

            .all(axis=1)

            .sum()

        ),

        (

            (

                xai_df["XAI_explanation_status"]

                == "PARTIAL_INDEX_AVAILABILITY"

            ).sum()

        ),

        (

            (

                xai_df["XAI_explanation_status"]

                == "NO_INDEX_AVAILABLE"

            ).sum()

        )

    ]

})


summary.to_csv(

    SUMMARY_FILE,

    index=False

)


# ==========================================================
# 20. DISPLAY SAMPLE EXPLANATION
# ==========================================================

print("\n============================================")

print("SAMPLE UALIF XAI EXPLANATION")

print("============================================")


sample = xai_df[

    xai_df["XAI_explanation_status"]

    == "ALL_FOUR_INDEXES_AVAILABLE"

].head(1)


if not sample.empty:

    row = sample.iloc[0]


    print("\nLearner ID:")

    print(row["unified_learner_id"])


    print("\nLPI Explanation:")

    print(row["LPI_explanation"])


    print("\nLPrI Explanation:")

    print(row["LPrI_explanation"])


    print("\nLEI Explanation:")

    print(row["LEI_explanation_XAI"])


    print("\nLCI Explanation:")

    print(row["LCI_explanation_XAI"])


    print("\nUnified Explanation:")

    print(row["UALIF_unified_explanation"])


# ==========================================================
# 21. DISPLAY FINAL SUMMARY
# ==========================================================

print("\n============================================")

print("UALIF XAI EXECUTION SUMMARY")

print("============================================")

print(summary.to_string(index=False))


print("\nComponent validation:")

print(validation_summary.to_string(index=False))


print("\n============================================")

print("UALIF XAI ENGINE COMPLETED SUCCESSFULLY")

print("============================================")


print("\nGenerated files:")

print("1.", OUTPUT_FILE)

print("2.", SUMMARY_FILE)

print("3.", VALIDATION_FILE)


print("\nAll outputs saved in:")

print(PROCESSED_PATH)