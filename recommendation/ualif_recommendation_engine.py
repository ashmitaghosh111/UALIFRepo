import pandas as pd
import numpy as np

from pathlib import Path


# ==========================================================
# 1. PATH CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "ualif_xai_explanations.csv"

SUMMARY_FILE = PROCESSED_PATH / "ualif_recommendation_summary.csv"

LEARNER_OUTPUT = PROCESSED_PATH / "ualif_learner_recommendations.csv"

DETAIL_OUTPUT = PROCESSED_PATH / "ualif_recommendation_details.csv"


# ==========================================================
# 2. LOAD DATASET
# ==========================================================

print("\n============================================")
print("UALIF RECOMMENDATION ENGINE")
print("============================================")

print("\nLoading XAI learner dataset...")

df = pd.read_csv(INPUT_FILE)

print("Total learner contexts:", len(df))


# ==========================================================
# 3. VALIDATE INPUT DATA
# ==========================================================

required_columns = [

    "unified_learner_id",

    "code_module",

    "code_presentation",

    "LPI_score",

    "LPrI_score",

    "LEI_score",

    "LCI_score",

    "XAI_explanation_status"

]

missing_columns = [

    column for column in required_columns

    if column not in df.columns

]

if missing_columns:

    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


if df["unified_learner_id"].duplicated().any():

    raise ValueError(
        "Duplicate learner contexts detected."
    )


index_columns = [

    "LPI_score",

    "LPrI_score",

    "LEI_score",

    "LCI_score"

]

for column in index_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


print("Input validation completed.")


# ==========================================================
# 4. DEFINE EXPLORATORY INTERPRETATION THRESHOLDS
# ==========================================================

# These are descriptive thresholds for the prototype.
# They are not validated academic grading boundaries.

LOW_THRESHOLD = 25

HIGH_THRESHOLD = 75


def classify_index(score):

    if pd.isna(score):

        return "INSUFFICIENT_EVIDENCE"

    if score <= LOW_THRESHOLD:

        return "LOW_RELATIVE_RANGE"

    elif score >= HIGH_THRESHOLD:

        return "HIGH_RELATIVE_RANGE"

    else:

        return "INTERMEDIATE_RELATIVE_RANGE"


for column in index_columns:

    df[column.replace("_score", "_band")] = df[column].apply(
        classify_index
    )


# ==========================================================
# 5. RECOMMENDATION STORAGE
# ==========================================================

recommendations = []


def add_recommendation(

    row,

    index_name,

    category,

    priority,

    recommendation,

    rationale,

    limitation

):

    recommendations.append({

        "unified_learner_id":
            row["unified_learner_id"],

        "code_module":
            row["code_module"],

        "code_presentation":
            row["code_presentation"],

        "index":
            index_name,

        "category":
            category,

        "priority":
            priority,

        "recommendation":
            recommendation,

        "evidence_based_rationale":
            rationale,

        "interpretation_limitation":
            limitation

    })


# ==========================================================
# 6. LPI RECOMMENDATIONS
# ==========================================================

def recommend_lpi(row):

    score = row["LPI_score"]

    if pd.isna(score):

        add_recommendation(

            row,

            "LPI",

            "INSUFFICIENT_EVIDENCE",

            "NOT_ASSIGNED",

            "Collect sufficient assessment evidence before "
            "generating a performance-focused recommendation.",

            "A reliable LPI score is unavailable.",

            "Missing assessment evidence must not be "
            "interpreted as poor academic performance."

        )

        return


    if score <= LOW_THRESHOLD:

        add_recommendation(

            row,

            "LPI",

            "PERFORMANCE_SUPPORT",

            "HIGH",

            "Review assessment feedback, identify difficult "
            "topics, and introduce targeted practice exercises.",

            f"The learner's LPI score is {score:.2f}, "
            "within the lower relative performance range.",

            "LPI represents relative assessment performance, "
            "not absolute mastery or learning effectiveness."

        )


    elif score >= HIGH_THRESHOLD:

        add_recommendation(

            row,

            "LPI",

            "PERFORMANCE_ENRICHMENT",

            "LOW",

            "Provide advanced practice activities and "
            "opportunities for deeper subject exploration.",

            f"The learner's LPI score is {score:.2f}, "
            "within the higher relative performance range.",

            "High relative performance does not guarantee "
            "mastery of every topic."

        )


    else:

        add_recommendation(

            row,

            "LPI",

            "PERFORMANCE_DEVELOPMENT",

            "MEDIUM",

            "Continue structured assessment preparation "
            "and periodically review feedback to identify "
            "opportunities for improvement.",

            f"The learner's LPI score is {score:.2f}, "
            "within the intermediate relative performance range.",

            "The classification is exploratory and "
            "cohort-relative."

        )


# ==========================================================
# 7. LPrI RECOMMENDATIONS
# ==========================================================

def recommend_lpri(row):

    score = row["LPrI_score"]

    if pd.isna(score):

        add_recommendation(

            row,

            "LPrI",

            "INSUFFICIENT_EVIDENCE",

            "NOT_ASSIGNED",

            "Collect additional assessment observations "
            "across distinct dates before evaluating "
            "learning progression.",

            "The required progression evidence is unavailable.",

            "Insufficient evidence does not indicate "
            "a lack of learning progression."

        )

        return


    if score <= LOW_THRESHOLD:

        add_recommendation(

            row,

            "LPrI",

            "PROGRESSION_SUPPORT",

            "HIGH",

            "Introduce milestone-based learning objectives, "
            "regular formative assessments, and periodic "
            "progress reviews.",

            f"The learner's LPrI score is {score:.2f}, "
            "within the lower relative progression range.",

            "LPrI reflects observed progression patterns "
            "and does not predict future performance."

        )


    elif score >= HIGH_THRESHOLD:

        add_recommendation(

            row,

            "LPrI",

            "PROGRESSION_ENRICHMENT",

            "LOW",

            "Maintain the existing learning routine and "
            "introduce progressively challenging learning "
            "milestones.",

            f"The learner's LPrI score is {score:.2f}, "
            "within the higher relative progression range.",

            "A higher LPrI indicates stronger relative "
            "progression evidence, not guaranteed future success."

        )


    else:

        add_recommendation(

            row,

            "LPrI",

            "PROGRESSION_DEVELOPMENT",

            "MEDIUM",

            "Use regular checkpoints and formative assessments "
            "to monitor changes in learning progression.",

            f"The learner's LPrI score is {score:.2f}, "
            "within the intermediate relative progression range.",

            "Progression classifications are exploratory "
            "and cohort-relative."

        )


# ==========================================================
# 8. LEI RECOMMENDATIONS
# ==========================================================

def recommend_lei(row):

    score = row["LEI_score"]

    if pd.isna(score):

        add_recommendation(

            row,

            "LEI",

            "INSUFFICIENT_EVIDENCE",

            "NOT_ASSIGNED",

            "Collect additional digital learning activity "
            "evidence before evaluating engagement patterns.",

            "Usable VLE engagement evidence is unavailable.",

            "Missing activity records must not be interpreted "
            "as zero engagement."

        )

        return


    if score <= LOW_THRESHOLD:

        add_recommendation(

            row,

            "LEI",

            "ENGAGEMENT_SUPPORT",

            "MEDIUM",

            "Explore opportunities for regular participation "
            "through relevant learning activities, practice "
            "resources, and interactive exercises.",

            f"The learner's LEI score is {score:.2f}, "
            "within the lower relative engagement range.",

            "VLE clicks are activity proxies and do not "
            "directly measure attention or comprehension."

        )


    elif score >= HIGH_THRESHOLD:

        add_recommendation(

            row,

            "LEI",

            "ENGAGEMENT_ENRICHMENT",

            "LOW",

            "Maintain meaningful learning participation "
            "while ensuring that activities remain aligned "
            "with the learner's learning objectives.",

            f"The learner's LEI score is {score:.2f}, "
            "within the higher relative engagement range.",

            "High recorded engagement does not necessarily "
            "indicate high learning effectiveness."

        )


    else:

        add_recommendation(

            row,

            "LEI",

            "ENGAGEMENT_DEVELOPMENT",

            "LOW",

            "Review the relevance and distribution of "
            "learning activities and encourage purposeful "
            "participation.",

            f"The learner's LEI score is {score:.2f}, "
            "within the intermediate relative engagement range.",

            "Engagement scores reflect recorded activity "
            "patterns rather than actual attention."

        )


# ==========================================================
# 9. LCI RECOMMENDATIONS
# ==========================================================

def recommend_lci(row):

    score = row["LCI_score"]

    if pd.isna(score):

        add_recommendation(

            row,

            "LCI",

            "INSUFFICIENT_EVIDENCE",

            "NOT_ASSIGNED",

            "Gather additional assessment observations "
            "across distinct dates before interpreting "
            "performance consistency.",

            "Both required stability components are not available.",

            "Missing consistency evidence must not be "
            "interpreted as inconsistent performance."

        )

        return


    if score <= LOW_THRESHOLD:

        add_recommendation(

            row,

            "LCI",

            "CONSISTENCY_SUPPORT",

            "MEDIUM",

            "Introduce regular revision schedules, "
            "smaller learning milestones, and periodic "
            "assessment reviews.",

            f"The learner's LCI score is {score:.2f}, "
            "within the lower relative stability range.",

            "Lower LCI indicates greater observed variability "
            "relative to the cohort; it does not establish "
            "the cause of that variability."

        )


    elif score >= HIGH_THRESHOLD:

        add_recommendation(

            row,

            "LCI",

            "CONSISTENCY_MAINTENANCE",

            "LOW",

            "Maintain a structured learning routine and "
            "review the direction of performance alongside "
            "the LPI and LPrI scores.",

            f"The learner's LCI score is {score:.2f}, "
            "within the higher relative stability range.",

            "High consistency can occur during either "
            "improving or declining performance. Stability "
            "alone is not evidence of achievement."

        )


    else:

        add_recommendation(

            row,

            "LCI",

            "CONSISTENCY_DEVELOPMENT",

            "LOW",

            "Continue periodic assessment reviews and "
            "monitor changes in performance variability.",

            f"The learner's LCI score is {score:.2f}, "
            "within the intermediate relative stability range.",

            "LCI is a relative stability indicator, "
            "not a measure of academic achievement."

        )


# ==========================================================
# 10. CROSS-INDEX RECOMMENDATIONS
# ==========================================================

def recommend_combined_pattern(row):

    lpi = row["LPI_score"]

    lei = row["LEI_score"]

    if pd.isna(lpi) or pd.isna(lei):

        return

    # High engagement + low performance.

    if lei >= HIGH_THRESHOLD and lpi <= LOW_THRESHOLD:

        add_recommendation(

            row,

            "LPI_LEI",

            "ENGAGEMENT_PERFORMANCE_MISMATCH",

            "HIGH",

            "Review whether the learner's recorded learning "
            "activities are aligned with assessment objectives. "
            "Consider targeted assessment practice and feedback.",

            "The learner has a higher relative engagement score "
            "alongside a lower relative performance score.",

            "This pattern identifies an analytical contrast. "
            "It does not establish that engagement activities "
            "caused lower performance."

        )


    # Low engagement + high performance.

    elif lei <= LOW_THRESHOLD and lpi >= HIGH_THRESHOLD:

        add_recommendation(

            row,

            "LPI_LEI",

            "PERFORMANCE_WITH_LOWER_RECORDED_ENGAGEMENT",

            "LOW",

            "Review whether the learner's current learning "
            "approach is sufficient and whether additional "
            "learning resources would be beneficial.",

            "The learner has higher relative performance "
            "alongside lower recorded engagement.",

            "Low recorded VLE activity does not necessarily "
            "indicate low overall learning engagement. "
            "Learning may occur outside the recorded platform."

        )


    # High engagement + high performance.

    elif lei >= HIGH_THRESHOLD and lpi >= HIGH_THRESHOLD:

        add_recommendation(

            row,

            "LPI_LEI",

            "POSITIVE_ENGAGEMENT_PERFORMANCE_PATTERN",

            "LOW",

            "Maintain the existing learning approach and "
            "consider enrichment activities.",

            "Both relative engagement and relative performance "
            "are within their higher ranges.",

            "The association is descriptive and does not "
            "demonstrate causation."

        )


    # Low engagement + low performance.

    elif lei <= LOW_THRESHOLD and lpi <= LOW_THRESHOLD:

        add_recommendation(

            row,

            "LPI_LEI",

            "COMBINED_LEARNING_SUPPORT",

            "HIGH",

            "Consider a structured learning support plan "
            "combining relevant learning resources, "
            "assessment preparation, and periodic progress reviews.",

            "Both relative engagement and relative performance "
            "are within their lower ranges.",

            "The observed pattern does not establish why "
            "the learner has these scores."

        )


# ==========================================================
# 11. GENERATE RECOMMENDATIONS
# ==========================================================

print("\nGenerating index-based recommendations...")

for _, row in df.iterrows():

    recommend_lpi(row)

    recommend_lpri(row)

    recommend_lei(row)

    recommend_lci(row)

    recommend_combined_pattern(row)


details_df = pd.DataFrame(recommendations)


# ==========================================================
# 12. CREATE LEARNER-LEVEL RECOMMENDATION SUMMARY
# ==========================================================

print("\nCreating learner-level recommendations...")

priority_order = {

    "HIGH": 1,

    "MEDIUM": 2,

    "LOW": 3,

    "NOT_ASSIGNED": 4

}


details_df["priority_order"] = details_df["priority"].map(
    priority_order
)


details_df = details_df.sort_values(

    by=[

        "unified_learner_id",

        "priority_order"

    ]

)


def combine_recommendations(group):

    return " | ".join(

        group["recommendation"].astype(str).tolist()

    )


learner_recommendations = (

    details_df.groupby("unified_learner_id")

    .apply(combine_recommendations)

    .reset_index(name="personalised_recommendations")

)


# Preserve every original learner context.

learner_output = df.merge(

    learner_recommendations,

    on="unified_learner_id",

    how="left",

    validate="one_to_one"

)


learner_output["personalised_recommendations"] = (

    learner_output["personalised_recommendations"]

    .fillna(

        "No recommendation generated."

    )

)


# ==========================================================
# 13. RECOMMENDATION PRIORITY SUMMARY
# ==========================================================

print("\nGenerating recommendation statistics...")

priority_summary = (

    details_df["priority"]

    .value_counts()

    .rename_axis("priority")

    .reset_index(name="recommendation_count")

)


category_summary = (

    details_df["category"]

    .value_counts()

    .rename_axis("recommendation_category")

    .reset_index(name="recommendation_count")

)


index_summary = (

    details_df["index"]

    .value_counts()

    .rename_axis("index")

    .reset_index(name="recommendation_count")

)


# ==========================================================
# 14. SAVE OUTPUT FILES
# ==========================================================

print("\nSaving recommendation outputs...")

learner_output.to_csv(

    LEARNER_OUTPUT,

    index=False

)


details_df.drop(

    columns=["priority_order"],

    errors="ignore"

).to_csv(

    DETAIL_OUTPUT,

    index=False

)


priority_summary.to_csv(

    SUMMARY_FILE,

    index=False

)


# ==========================================================
# 15. FINAL VALIDATION
# ==========================================================

print("\n============================================")

print("RECOMMENDATION ENGINE VALIDATION")

print("============================================")


print(

    "Original learner contexts:",

    len(df)

)


print(

    "Final learner contexts:",

    len(learner_output)

)


print(

    "Generated recommendation records:",

    len(details_df)

)


print(

    "Unique learners in output:",

    learner_output["unified_learner_id"].nunique()

)


assert len(learner_output) == len(df)

assert learner_output["unified_learner_id"].is_unique

assert len(details_df) > 0


print("\nPriority distribution:")

print(priority_summary.to_string(index=False))


print("\nRecommendation categories:")

print(category_summary.to_string(index=False))


print("\nRecommendations by index:")

print(index_summary.to_string(index=False))


# ==========================================================
# 16. DISPLAY SAMPLE LEARNER
# ==========================================================

print("\n============================================")

print("SAMPLE LEARNER RECOMMENDATIONS")

print("============================================")


sample_id = learner_output.loc[

    learner_output["personalised_recommendations"]

    != "No recommendation generated.",

    "unified_learner_id"

].iloc[0]


sample = learner_output[

    learner_output["unified_learner_id"] == sample_id

].iloc[0]


print("\nLearner ID:", sample_id)

print("\nLPI:", sample["LPI_score"])

print("LPrI:", sample["LPrI_score"])

print("LEI:", sample["LEI_score"])

print("LCI:", sample["LCI_score"])


print("\nPersonalised recommendations:")

print(sample["personalised_recommendations"])


# ==========================================================
# 17. COMPLETION
# ==========================================================

print("\n============================================")

print("UALIF RECOMMENDATION ENGINE COMPLETED")

print("============================================")


print("\nGenerated files:")

print(LEARNER_OUTPUT)

print(DETAIL_OUTPUT)

print(SUMMARY_FILE)

print("\nAll files saved in:")

print(PROCESSED_PATH)