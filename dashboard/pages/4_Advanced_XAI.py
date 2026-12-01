import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="UALIF | Advanced XAI",
    page_icon="🔍",
    layout="wide"
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATA_PATH = PROJECT_ROOT / "dataset" / "processed"

XAI_FILE = DATA_PATH / "ualif_xai_explanations.csv"

INTELLIGENCE_FILE = (
    DATA_PATH / "unified_learner_intelligence.csv"
)

RECOMMENDATION_FILE = (
    DATA_PATH / "ualif_recommendation_details.csv"
)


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

    xai = pd.read_csv(XAI_FILE)

    intelligence = pd.read_csv(INTELLIGENCE_FILE)

    recommendations = pd.read_csv(RECOMMENDATION_FILE)

    for frame in [xai, intelligence, recommendations]:

        frame["unified_learner_id"] = (
            frame["unified_learner_id"].astype(str)
        )

    return xai, intelligence, recommendations


required_files = [
    XAI_FILE,
    INTELLIGENCE_FILE,
    RECOMMENDATION_FILE
]

missing_files = [
    file for file in required_files
    if not file.exists()
]

if missing_files:

    st.error("Required UALIF files are missing.")

    for file in missing_files:
        st.code(str(file))

    st.stop()


try:

    xai_data, intelligence, recommendations = load_data()

except Exception as error:

    st.error(f"Unable to load datasets: {error}")

    st.stop()


# ============================================================
# 5. REQUIRED COLUMN VALIDATION
# ============================================================

required_xai_columns = [
    "unified_learner_id",
    "LPI_score",
    "LPrI_score",
    "LEI_score",
    "LCI_score",
    "LPI_explanation",
    "LPrI_explanation",
    "LEI_explanation_XAI",
    "LCI_explanation_XAI",
    "UALIF_unified_explanation"
]

missing_columns = [
    column
    for column in required_xai_columns
    if column not in xai_data.columns
]

if missing_columns:

    st.error(
        f"Missing XAI columns: {missing_columns}"
    )

    st.stop()


# ============================================================
# 6. INDEX CONFIGURATION
# ============================================================

INDEX_CONFIG = {

    "LPI": {
        "name": "Learning Performance Index",
        "score": "LPI_score",
        "explanation": "LPI_explanation",
        "components": [
            "relative_performance_average",
            "average_score",
            "available_scores",
            "score_availability_percentage"
        ]
    },

    "LPrI": {
        "name": "Learning Progression Index",
        "score": "LPrI_score",
        "explanation": "LPrI_explanation",
        "components": [
            "net_progression_change",
            "improvement_percentage",
            "progression_percentile",
            "improvement_percentile",
            "distinct_dates"
        ]
    },

    "LEI": {
        "name": "Learning Engagement Index",
        "score": "LEI_score",
        "explanation": "LEI_explanation_XAI",
        "components": [
            "engagement_volume",
            "activity_breadth",
            "activity_evenness",
            "total_activity_interactions",
            "total_activity_types"
        ]
    },

    "LCI": {
        "name": "Learning Consistency Index",
        "score": "LCI_score",
        "explanation": "LCI_explanation_XAI",
        "components": [
            "relative_performance_stability",
            "temporal_performance_stability",
            "relative_component_contribution",
            "temporal_component_contribution"
        ]
    }
}


# ============================================================
# 7. HEADER
# ============================================================

st.title("🔍 UALIF Advanced Explainable AI")

st.markdown("""
Understand the analytical reasoning behind UALIF learner intelligence
scores through transparent, evidence-based explanations.

This module connects index outputs with their underlying analytical
components and associated interpretation limitations.
""")

st.markdown("---")


# ============================================================
# 8. LEARNER SEARCH
# ============================================================

st.sidebar.header("Learner Selection")

learner_ids = sorted(
    xai_data["unified_learner_id"]
    .dropna()
    .unique()
    .tolist()
)

search_text = st.sidebar.text_input(
    "Search Unified Learner ID",
    placeholder="Example: 11391_AAA_2013J"
)

if search_text.strip():

    matching_ids = [
        learner_id
        for learner_id in learner_ids
        if search_text.lower() in learner_id.lower()
    ]

else:

    matching_ids = []

if not matching_ids:

    st.info(
        "Enter a Unified Learner ID in the sidebar to explore "
        "the learner's explainable intelligence profile."
    )

    st.caption(
        f"XAI learner records available: {len(learner_ids):,}"
    )

    st.stop()


selected_learner = st.sidebar.selectbox(
    "Select Learner",
    matching_ids
)


# ============================================================
# 9. RETRIEVE LEARNER DATA
# ============================================================

learner_xai = xai_data[
    xai_data["unified_learner_id"] == selected_learner
]

learner_profile = intelligence[
    intelligence["unified_learner_id"] == selected_learner
]

learner_recommendations = recommendations[
    recommendations["unified_learner_id"] == selected_learner
]

if learner_xai.empty:

    st.error("XAI record not found.")

    st.stop()

xai = learner_xai.iloc[0]

profile = (
    learner_profile.iloc[0]
    if not learner_profile.empty
    else None
)


# ============================================================
# 10. LEARNER INFORMATION
# ============================================================

st.subheader("👤 Learner Information")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Learner ID",
        str(selected_learner)
    )

with col2:

    st.metric(
        "Course Module",
        str(xai.get("code_module", "N/A"))
    )

with col3:

    st.metric(
        "Course Presentation",
        str(xai.get("code_presentation", "N/A"))
    )


# ============================================================
# 11. INDEX SCORE OVERVIEW
# ============================================================

st.markdown("---")

st.subheader("🧠 Explainable Index Overview")

score_columns = st.columns(4)

for position, index_name in enumerate(INDEX_CONFIG):

    score_column = INDEX_CONFIG[index_name]["score"]

    score = xai.get(score_column)

    with score_columns[position]:

        if pd.notna(score):

            st.metric(
                index_name,
                f"{float(score):.2f}"
            )

        else:

            st.metric(
                index_name,
                "N/A"
            )

        st.caption(
            INDEX_CONFIG[index_name]["name"]
        )


# ============================================================
# 12. SELECT INDEX
# ============================================================

st.markdown("---")

st.subheader("Explore Index Explanation")

selected_index = st.selectbox(
    "Select Index for Explainability Analysis",
    list(INDEX_CONFIG.keys())
)

configuration = INDEX_CONFIG[selected_index]

score = xai.get(configuration["score"])

explanation = xai.get(configuration["explanation"])


# ============================================================
# 13. SELECTED INDEX EXPLANATION
# ============================================================

st.markdown(
    f"### {configuration['name']}"
)

if pd.notna(score):

    st.metric(
        "Analytical Index Score",
        f"{float(score):.2f}/100"
    )

else:

    st.warning(
        "The selected index score is unavailable because "
        "the required evidence is insufficient."
    )


if pd.notna(explanation):

    st.info(str(explanation))

else:

    st.info(
        "No explanation is available for this index."
    )


# ============================================================
# 14. COMPONENT-LEVEL EVIDENCE
# ============================================================

st.markdown("---")

st.subheader("📊 Underlying Analytical Components")

component_data = []

for component in configuration["components"]:

    if component in xai.index:

        value = xai[component]

        if pd.notna(value):

            component_data.append({

                "Component": component.replace(
                    "_", " "
                ).title(),

                "Observed Value": value

            })


if component_data:

    component_df = pd.DataFrame(component_data)

    st.dataframe(
        component_df,
        width="stretch",
        hide_index=True
    )

else:

    st.info(
        "No component-level evidence is available."
    )


# ============================================================
# 15. LEI CONTRIBUTION VISUALIZATION
# ============================================================

if selected_index == "LEI":

    st.markdown("---")

    st.subheader("LEI Component Contributions")

    lei_components = [
        "engagement_volume",
        "activity_breadth",
        "activity_evenness"
    ]

    lei_values = []

    for component in lei_components:

        value = xai.get(component)

        if pd.notna(value):
            lei_values.append(float(value))
        else:
            lei_values.append(None)

    if all(value is not None for value in lei_values):

        contribution_values = [
            value / 3
            for value in lei_values
        ]

        fig_lei = go.Figure()

        fig_lei.add_trace(
            go.Bar(
                x=[
                    "Engagement Volume",
                    "Activity Breadth",
                    "Activity Evenness"
                ],
                y=contribution_values,
                text=[
                    f"{value:.2f}"
                    for value in contribution_values
                ],
                textposition="outside",
                name="Component Contribution"
            )
        )

        fig_lei.update_layout(
            title="Equal-Weight LEI Component Contributions",
            template="plotly_dark",
            paper_bgcolor="#0E1117",
            plot_bgcolor="#0E1117",
            font_color="#E2E8F0",
            yaxis_title="Contribution to LEI Score",
            height=450
        )

        st.plotly_chart(
            fig_lei,
            width="stretch"
        )

        st.caption(
            "Each component contributes one-third of the LEI score. "
            "These values are calculated using the provisional "
            "equal-weight formulation."
        )


# ============================================================
# 16. LCI CONTRIBUTION VISUALIZATION
# ============================================================

if selected_index == "LCI":

    st.markdown("---")

    st.subheader("LCI Component Contributions")

    relative_contribution = xai.get(
        "relative_component_contribution"
    )

    temporal_contribution = xai.get(
        "temporal_component_contribution"
    )

    if (
        pd.notna(relative_contribution)
        and pd.notna(temporal_contribution)
    ):

        fig_lci = go.Figure()

        fig_lci.add_trace(
            go.Bar(
                x=[
                    "Relative Performance Stability",
                    "Temporal Performance Stability"
                ],
                y=[
                    relative_contribution,
                    temporal_contribution
                ],
                text=[
                    f"{relative_contribution:.2f}",
                    f"{temporal_contribution:.2f}"
                ],
                textposition="outside"
            )
        )

        fig_lci.update_layout(
            title="LCI Component Contributions",
            template="plotly_dark",
            paper_bgcolor="#0E1117",
            plot_bgcolor="#0E1117",
            font_color="#E2E8F0",
            yaxis_title="Contribution to LCI Score",
            height=450
        )

        st.plotly_chart(
            fig_lci,
            width="stretch"
        )

        st.caption(
            "The LCI uses equal weights for relative performance "
            "stability and temporal performance stability."
        )

    else:

        st.info(
            "LCI component contributions are unavailable."
        )


# ============================================================
# 17. LPI EVIDENCE VISUALIZATION
# ============================================================

if selected_index == "LPI":

    st.markdown("---")

    st.subheader("LPI Assessment Evidence")

    evidence_metrics = [
        ("Average Assessment Score", "average_score"),
        ("Valid Assessment Records", "available_scores"),
        ("Score Availability (%)", "score_availability_percentage"),
        ("Relative Performance", "relative_performance_average")
    ]

    metric_columns = st.columns(4)

    for position, (label, field) in enumerate(evidence_metrics):

        value = xai.get(field)

        with metric_columns[position]:

            if pd.notna(value):

                if isinstance(value, (int, float)):

                    st.metric(label, f"{value:.2f}")

                else:

                    st.metric(label, str(value))

            else:

                st.metric(label, "N/A")


    st.caption(
        "LPI is based on relative assessment performance. "
        "Average score and evidence counts are contextual "
        "information, not additional formula components."
    )


# ============================================================
# 18. LPrI PROGRESSION VISUALIZATION
# ============================================================

if selected_index == "LPrI":

    st.markdown("---")

    st.subheader("LPrI Progression Evidence")

    progression_metrics = [
        ("Net Progression Change", "net_progression_change"),
        ("Improvement Percentage", "improvement_percentage"),
        ("Progression Percentile", "progression_percentile"),
        ("Improvement Percentile", "improvement_percentile"),
        ("Distinct Assessment Dates", "distinct_dates")
    ]

    progression_data = []

    for label, field in progression_metrics:

        value = xai.get(field)

        if pd.notna(value):

            progression_data.append({

                "Metric": label,

                "Value": float(value)

            })


    if progression_data:

        progression_df = pd.DataFrame(progression_data)

        fig_progression = px.bar(
            progression_df,
            x="Metric",
            y="Value",
            text="Value",
            title="LPrI Progression Evidence"
        )

        fig_progression.update_traces(
            texttemplate="%{text:.2f}",
            textposition="outside"
        )

        fig_progression.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0E1117",
            plot_bgcolor="#0E1117",
            font_color="#E2E8F0",
            height=450
        )

        st.plotly_chart(
            fig_progression,
            width="stretch"
        )


    st.caption(
        "LPrI combines normalized net progression and improvement "
        "frequency. These evidence fields are not all direct "
        "formula components."
    )


# ============================================================
# 19. UNIFIED LEARNER EXPLANATION
# ============================================================

st.markdown("---")

st.subheader("🌐 Unified Learner Intelligence Explanation")

unified_explanation = xai.get(
    "UALIF_unified_explanation"
)

if pd.notna(unified_explanation):

    st.success(
        str(unified_explanation)
    )

else:

    st.info(
        "Unified explanation is unavailable."
    )


# ============================================================
# 20. EVIDENCE SUFFICIENCY
# ============================================================

st.markdown("---")

st.subheader("📌 Evidence Sufficiency and Availability")

evidence_fields = [
    ("LPI", "LPI_score"),
    ("LPrI", "LPrI_score"),
    ("LEI", "LEI_score"),
    ("LCI", "LCI_score")
]

evidence_status = []

for index_name, score_field in evidence_fields:

    value = xai.get(score_field)

    evidence_status.append({

        "Index": index_name,

        "Score Available": (
            "Available"
            if pd.notna(value)
            else "Insufficient Evidence"
        )

    })


evidence_df = pd.DataFrame(evidence_status)

st.dataframe(
    evidence_df,
    width="stretch",
    hide_index=True
)


# ============================================================
# 21. INTERPRETATION LIMITATIONS
# ============================================================

st.markdown("---")

st.subheader("⚠️ Interpretation Limitations")

limitations = xai.get(
    "interpretation_limitations"
)

if pd.notna(limitations):

    st.warning(str(limitations))

else:

    st.info(
        "No general interpretation limitation is available."
    )


index_limitation_fields = [
    ("LEI", "LEI_limitations"),
    ("LCI", "LCI_dashboard_status")
]

for label, field in index_limitation_fields:

    value = xai.get(field)

    if pd.notna(value):

        st.write(f"**{label}:** {value}")


# ============================================================
# 22. RECOMMENDATION CONNECTION
# ============================================================

st.markdown("---")

st.subheader("💡 Evidence-to-Recommendation Connection")

if not learner_recommendations.empty:

    st.write(
        "Recommendations generated for the selected learner:"
    )

    for _, row in learner_recommendations.iterrows():

        with st.expander(
            f"{row.get('priority', 'N/A')} | "
            f"{row.get('category', 'Recommendation')}"
        ):

            st.markdown("**Recommendation**")

            st.write(
                row.get("recommendation", "N/A")
            )

            st.markdown("**Evidence-Based Rationale**")

            st.write(
                row.get("evidence_based_rationale", "N/A")
            )

            st.markdown("**Interpretation Limitation**")

            st.write(
                row.get("interpretation_limitation", "N/A")
            )

else:

    st.info(
        "No recommendations are available for this learner."
    )


# ============================================================
# 23. DOWNLOAD XAI REPORT
# ============================================================

st.markdown("---")

st.subheader("📥 Export Learner XAI Report")

report_columns = [
    "unified_learner_id",
    "code_module",
    "code_presentation",
    "LPI_score",
    "LPrI_score",
    "LEI_score",
    "LCI_score",
    "LPI_explanation",
    "LPrI_explanation",
    "LEI_explanation_XAI",
    "LCI_explanation_XAI",
    "UALIF_unified_explanation",
    "interpretation_limitations"
]

available_report_columns = [
    column
    for column in report_columns
    if column in xai_data.columns
]

report = learner_xai[available_report_columns]

st.download_button(
    label="Download Learner XAI Report",
    data=report.to_csv(index=False).encode("utf-8"),
    file_name=f"UALIF_XAI_{selected_learner}.csv",
    mime="text/csv",
    width="stretch"
)


# ============================================================
# 24. RESEARCH DISCLAIMER
# ============================================================

st.markdown("---")

st.info("""
**Research Note**

UALIF currently uses a transparent, rule-based explainability
approach. The explanations describe the underlying analytical
features, index calculations and evidence availability.

This implementation does not claim to use SHAP, LIME or a trained
machine-learning explanation model.

The displayed indices are exploratory research measures and
should not be interpreted as validated academic grades,
causal explanations or direct measures of learning effectiveness.
""")


# ============================================================
# 25. FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    "### 🎓 UALIF – Unified Adaptive Learning Intelligence Framework"
)

st.caption(
    "Learning Performance Analysis in Digital Education"
)

st.caption(
    "Advanced Explainable AI | Research Prototype | OULAD Dataset"
)
