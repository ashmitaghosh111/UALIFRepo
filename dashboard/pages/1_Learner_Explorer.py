import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from pathlib import Path


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="UALIF | Learner Explorer",
    page_icon="🎓",
    layout="wide"
)


# ============================================================
# 2. PROJECT PATHS - CORRECTED
# ============================================================

# Current file:
# UALIF/data_processing/pages/1_Learner_Explorer.py
#
# parent       = data_processing
# parent.parent = UALIF
#
# Therefore, two parent levels are required.

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATA_PATH = PROJECT_ROOT / "dataset" / "processed"

INTELLIGENCE_FILE = DATA_PATH / "unified_learner_intelligence.csv"
XAI_FILE = DATA_PATH / "ualif_xai_explanations.csv"
RECOMMENDATION_FILE = DATA_PATH / "ualif_recommendation_details.csv"


# ============================================================
# 3. CUSTOM STYLING
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #0E1117;
    color: #F1F5F9;
}

section[data-testid="stSidebar"] {
    background-color: #171E2B;
}

h1, h2, h3 {
    color: #F8FAFC !important;
}

p, label {
    color: #CBD5E1;
}

div[data-testid="stMetric"] {
    background-color: #1C2638;
    border: 1px solid #334155;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] p {
    color: #CBD5E1 !important;
}

div[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. LOAD DATASETS
# ============================================================

@st.cache_data
def load_data():

    intelligence = pd.read_csv(INTELLIGENCE_FILE)

    xai = pd.read_csv(XAI_FILE)

    recommendations = pd.read_csv(RECOMMENDATION_FILE)

    # Standardize learner identifiers

    intelligence["unified_learner_id"] = (
        intelligence["unified_learner_id"].astype(str)
    )

    xai["unified_learner_id"] = (
        xai["unified_learner_id"].astype(str)
    )

    recommendations["unified_learner_id"] = (
        recommendations["unified_learner_id"].astype(str)
    )

    return intelligence, xai, recommendations


# Validate dataset files before loading

required_files = [
    INTELLIGENCE_FILE,
    XAI_FILE,
    RECOMMENDATION_FILE
]

missing_files = [
    file for file in required_files
    if not file.exists()
]

if missing_files:

    st.error("Required UALIF dataset files could not be located.")

    for file in missing_files:
        st.code(str(file))

    st.info(
        "Check that the processed datasets exist inside "
        "UALIF/dataset/processed."
    )

    st.stop()


try:

    intelligence, xai_data, recommendation_data = load_data()

except Exception as error:

    st.error(f"Unable to load UALIF datasets: {error}")
    st.stop()


# ============================================================
# 5. VALIDATE REQUIRED COLUMNS
# ============================================================

required_intelligence_columns = [
    "unified_learner_id",
    "id_student",
    "code_module",
    "code_presentation",
    "LPI_score",
    "LPrI_score",
    "LEI_score",
    "LCI_score"
]

missing_columns = [
    column
    for column in required_intelligence_columns
    if column not in intelligence.columns
]

if missing_columns:

    st.error(
        f"Missing columns in intelligence dataset: {missing_columns}"
    )

    st.stop()


# ============================================================
# 6. HEADER
# ============================================================

st.title("🎓 UALIF Learner Explorer")

st.markdown("""
Explore an individual learner's multidimensional learning profile,
analytical index scores, explainable insights and personalized
learning recommendations.
""")

st.markdown("---")


# ============================================================
# 7. LEARNER SEARCH
# ============================================================

st.subheader("🔍 Search Learner")

learner_ids = sorted(
    intelligence["unified_learner_id"]
    .dropna()
    .unique()
    .tolist()
)

search_text = st.text_input(
    "Enter Unified Learner ID",
    placeholder="Example: 11391_AAA_2013J"
)

if search_text.strip():

    matching_ids = [
        learner_id
        for learner_id in learner_ids
        if search_text.strip().lower() in learner_id.lower()
    ]

else:

    matching_ids = []


if not matching_ids:

    st.info(
        "Enter a learner ID or part of an ID to find a learner."
    )

    st.caption(
        f"Total learner contexts available: {len(learner_ids):,}"
    )

    st.stop()


selected_learner_id = st.selectbox(
    "Select matching learner",
    matching_ids
)


# ============================================================
# 8. RETRIEVE LEARNER RECORDS
# ============================================================

learner = intelligence[
    intelligence["unified_learner_id"] == selected_learner_id
].iloc[0]


learner_xai = xai_data[
    xai_data["unified_learner_id"] == selected_learner_id
]


learner_recommendations = recommendation_data[
    recommendation_data["unified_learner_id"] == selected_learner_id
].copy()


# ============================================================
# 9. UNIFIED LEARNER PROFILE
# ============================================================

st.markdown("---")

st.subheader("👤 Unified Learner Profile")

profile_col1, profile_col2, profile_col3 = st.columns(3)

with profile_col1:

    st.metric(
        "Learner ID",
        str(learner["id_student"])
    )

    st.write("**Unified Learner ID**")
    st.code(selected_learner_id)


with profile_col2:

    st.write("**Course Module**")
    st.write(learner["code_module"])

    st.write("**Course Presentation**")
    st.write(learner["code_presentation"])


with profile_col3:

    st.write("**Final Result**")

    final_result = learner.get("final_result")

    st.write(
        str(final_result)
        if pd.notna(final_result)
        else "Not Available"
    )

    st.write("**Learning Evidence Status**")

    evidence_status = learner.get("learning_evidence_status")

    st.write(
        str(evidence_status)
        if pd.notna(evidence_status)
        else "Not Available"
    )


# ============================================================
# 10. COMPLETE LEARNER PROFILE
# ============================================================

with st.expander("📂 View Complete Learner Profile"):

    profile_fields = [
        "gender",
        "region",
        "highest_education",
        "imd_band",
        "age_band",
        "num_of_prev_attempts",
        "studied_credits",
        "disability",
        "final_result",
        "total_assessments_x",
        "available_scores",
        "missing_scores",
        "average_score",
        "highest_score",
        "lowest_score",
        "score_availability_percentage",
        "total_clicks",
        "interaction_records"
    ]

    profile_data = []

    for field in profile_fields:

        if field in learner.index:

            value = learner[field]

            if pd.isna(value):
                value = "Not Available"

            profile_data.append({
                "Attribute": field.replace("_", " ").title(),
                "Value": str(value)
            })

    st.dataframe(
        pd.DataFrame(profile_data),
        width="stretch",
        hide_index=True
    )


# ============================================================
# 11. FOUR ANALYTICAL INDEX SCORES
# ============================================================

st.markdown("---")

st.subheader("🧠 Multidimensional Learning Intelligence")

index_configuration = {
    "LPI": {
        "column": "LPI_score",
        "description": "Learning Performance Index"
    },
    "LPrI": {
        "column": "LPrI_score",
        "description": "Learning Progression Index"
    },
    "LEI": {
        "column": "LEI_score",
        "description": "Learning Engagement Index"
    },
    "LCI": {
        "column": "LCI_score",
        "description": "Learning Consistency Index"
    }
}

index_columns = st.columns(4)

for position, (index_name, configuration) in enumerate(
    index_configuration.items()
):

    score = learner[configuration["column"]]

    with index_columns[position]:

        if pd.notna(score):

            st.metric(
                label=index_name,
                value=f"{score:.2f}"
            )

        else:

            st.metric(
                label=index_name,
                value="N/A"
            )

        st.caption(configuration["description"])


# ============================================================
# 12. INDEX EVIDENCE AVAILABILITY
# ============================================================

st.markdown("---")

st.subheader("📌 Index Evidence Availability")

evidence_fields = [
    ("LPI", "LPI_evidence_status"),
    ("LPrI", "LPrI_evidence_status"),
    ("LEI", "LEI_evidence_status"),
    ("LCI", "LCI_evidence_status")
]

evidence_columns = st.columns(4)

for position, (index_name, field) in enumerate(evidence_fields):

    with evidence_columns[position]:

        if field in learner.index:

            status = learner[field]

            if pd.isna(status):
                status = "Not Available"

            st.write(f"**{index_name}**")
            st.info(str(status))


# ============================================================
# 13. LEARNER INTELLIGENCE RADAR CHART
# ============================================================

st.markdown("---")

st.subheader("📊 Learner Intelligence Profile")

radar_values = []
radar_labels = []

for index_name, configuration in index_configuration.items():

    score = learner[configuration["column"]]

    if pd.notna(score):

        radar_labels.append(index_name)
        radar_values.append(float(score))


if len(radar_values) >= 3:

    radar_values_closed = radar_values + [radar_values[0]]

    radar_labels_closed = radar_labels + [radar_labels[0]]

    fig_radar = go.Figure()

    fig_radar.add_trace(
        go.Scatterpolar(
            r=radar_values_closed,
            theta=radar_labels_closed,
            fill="toself",
            name="Learner Index Profile",
            line=dict(width=3)
        )
    )

    fig_radar.update_layout(
        title="Multidimensional Learner Intelligence",
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        font_color="#E2E8F0",
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )
        ),
        height=500
    )

    st.plotly_chart(
        fig_radar,
        width="stretch"
    )

else:

    st.info(
        "At least three index scores are required for the radar chart."
    )


# ============================================================
# 14. EXPLAINABLE AI INSIGHTS
# ============================================================

st.markdown("---")

st.subheader("🔎 Explainable AI – Learner Insights")

if not learner_xai.empty:

    explanation = learner_xai.iloc[0]

    explanation_fields = [
        ("LPI", "LPI_explanation"),
        ("LPrI", "LPrI_explanation"),
        ("LEI", "LEI_explanation_XAI"),
        ("LCI", "LCI_explanation_XAI"),
        ("Unified Intelligence", "UALIF_unified_explanation")
    ]

    for title, field in explanation_fields:

        with st.expander(f"💡 {title} Explanation"):

            if field in explanation.index:

                value = explanation[field]

                if pd.notna(value):
                    st.write(str(value))

                else:
                    st.info("No explanation available.")

            else:
                st.info(
                    "Explanation field is not available in the dataset."
                )

    st.success(
        "Learner-specific explainability information retrieved."
    )

else:

    st.warning(
        "No XAI explanation record found for this learner."
    )


# ============================================================
# 15. COMPONENT-LEVEL ANALYTICAL EVIDENCE
# ============================================================

st.markdown("---")

st.subheader("📈 Analytical Evidence Details")

if not learner_xai.empty:

    explanation = learner_xai.iloc[0]

    component_fields = [
        "average_score",
        "available_scores",
        "score_availability_percentage",
        "relative_performance_average",
        "distinct_dates",
        "total_assessments",
        "net_progression_change",
        "improvement_percentage",
        "progression_percentile",
        "improvement_percentile",
        "engagement_volume",
        "activity_breadth",
        "activity_evenness",
        "total_activity_interactions",
        "total_activity_types",
        "relative_performance_stability",
        "temporal_performance_stability",
        "relative_component_contribution",
        "temporal_component_contribution"
    ]

    component_data = []

    for field in component_fields:

        if field in explanation.index:

            value = explanation[field]

            if pd.notna(value):

                component_data.append({
                    "Analytical Feature": field.replace("_", " ").title(),
                    "Value": value
                })

    if component_data:

        st.dataframe(
            pd.DataFrame(component_data),
            width="stretch",
            hide_index=True
        )

else:

    st.info("Component-level XAI evidence is unavailable.")


# ============================================================
# 16. PERSONALIZED RECOMMENDATIONS
# ============================================================

st.markdown("---")

st.subheader("💡 Personalized Learning Recommendations")

if not learner_recommendations.empty:

    priority_order = {
        "HIGH": 0,
        "MEDIUM": 1,
        "LOW": 2,
        "NOT_ASSIGNED": 3
    }

    learner_recommendations["_priority_order"] = (
        learner_recommendations["priority"]
        .fillna("NOT_ASSIGNED")
        .astype(str)
        .str.upper()
        .map(priority_order)
        .fillna(4)
    )

    learner_recommendations = (
        learner_recommendations
        .sort_values("_priority_order")
    )

    st.metric(
        "Total Recommendations",
        f"{len(learner_recommendations):,}"
    )

    for _, recommendation in learner_recommendations.iterrows():

        priority = str(
            recommendation.get("priority", "NOT ASSIGNED")
        ).upper()

        category = recommendation.get(
            "category",
            "General Recommendation"
        )

        with st.expander(
            f"{priority} PRIORITY | {category}"
        ):

            st.markdown("**Recommendation**")

            st.write(
                recommendation.get(
                    "recommendation",
                    "Not available"
                )
            )

            st.markdown("**Evidence-Based Rationale**")

            st.write(
                recommendation.get(
                    "evidence_based_rationale",
                    "Not available"
                )
            )

            st.markdown("**Interpretation Limitation**")

            st.write(
                recommendation.get(
                    "interpretation_limitation",
                    "Not available"
                )
            )

else:

    st.info(
        "No personalized recommendation records are available "
        "for this learner."
    )


# ============================================================
# 17. LEARNER EVIDENCE SUMMARY
# ============================================================

st.markdown("---")

st.subheader("📋 Learner Intelligence Summary")

available_indices = sum(
    pd.notna(learner[configuration["column"]])
    for configuration in index_configuration.values()
)

summary_col1, summary_col2, summary_col3 = st.columns(3)

with summary_col1:

    st.metric(
        "Available Analytical Indices",
        f"{available_indices}/4"
    )

with summary_col2:

    score_count = learner.get("available_scores")

    st.metric(
        "Available Assessment Scores",
        str(score_count) if pd.notna(score_count) else "N/A"
    )

with summary_col3:

    clicks = learner.get("total_clicks")

    st.metric(
        "Recorded VLE Clicks",
        f"{int(clicks):,}" if pd.notna(clicks) else "N/A"
    )


# ============================================================
# 18. RESEARCH INTERPRETATION
# ============================================================

st.markdown("---")

st.subheader("⚠️ Research Interpretation")

st.info("""
**UALIF Interpretation Guidelines**

- LPI measures relative assessment performance.
- LPrI captures observed assessment progression.
- LEI represents recorded digital learning engagement patterns.
- LCI represents relative consistency in assessment performance.
- Index scores are analytical measures, not academic grades.
- Missing scores indicate insufficient evidence, not zero performance.
- Recommendations are generated through predefined analytical rules.
- The current implementation is a research prototype using OULAD data.
""")


# ============================================================
# 19. FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    "### 🎓 UALIF – Unified Adaptive Learning Intelligence Framework"
)

st.caption(
    "Learning Performance Analysis in Digital Education"
)

st.caption(
    "Individual Learner Intelligence | Research Prototype | OULAD Dataset"
)
