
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
# 2. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATA_PATH = PROJECT_ROOT / "dataset" / "processed"

INTELLIGENCE_FILE = DATA_PATH / "unified_learner_intelligence.csv"
XAI_FILE = DATA_PATH / "ualif_xai_explanations.csv"
RECOMMENDATION_FILE = DATA_PATH / "ualif_recommendation_details.csv"


# ============================================================
# 3. THEME CONFIGURATION
# ============================================================

st.sidebar.markdown("## ⚙️ Dashboard Settings")

theme_choice = st.sidebar.radio(
    "Dashboard Appearance",
    ["Dark", "Light"],
    horizontal=True,
    key="learner_explorer_theme"
)

if theme_choice == "Dark":

    THEME = {
        "background": "#0E1117",
        "sidebar": "#161B27",
        "card": "#1C2638",
        "input": "#202B3D",
        "border": "#334155",
        "text": "#E2E8F0",
        "heading": "#F8FAFC",
        "muted": "#CBD5E1",
        "subtle": "#94A3B8",
        "metric": "#FFFFFF",
        "alert": "#1E293B",
        "hover": "#334155",
        "table_header": "#263449",
        "plot_template": "plotly_dark",
        "grid": "#334155",
        "success_bg": "#123524",
        "warning_bg": "#3A2C13",
        "error_bg": "#3B1D25",
        "info_bg": "#172E45"
    }

else:

    THEME = {
        "background": "#F1F5F9",
        "sidebar": "#FFFFFF",
        "card": "#FFFFFF",
        "input": "#FFFFFF",
        "border": "#CBD5E1",
        "text": "#1E293B",
        "heading": "#0F172A",
        "muted": "#475569",
        "subtle": "#64748B",
        "metric": "#0F172A",
        "alert": "#E2E8F0",
        "hover": "#E2E8F0",
        "table_header": "#E2E8F0",
        "plot_template": "plotly_white",
        "grid": "#CBD5E1",
        "success_bg": "#DCFCE7",
        "warning_bg": "#FEF3C7",
        "error_bg": "#FEE2E2",
        "info_bg": "#DBEAFE"
    }


# ============================================================
# 4. GLOBAL THEME STYLING
# ============================================================

st.markdown(
    f"""
    <style>

    /* --------------------------------------------------------
       GLOBAL COLOUR VARIABLES
    -------------------------------------------------------- */

    :root {{
        --app-bg: {THEME["background"]};
        --sidebar-bg: {THEME["sidebar"]};
        --card-bg: {THEME["card"]};
        --input-bg: {THEME["input"]};
        --border-color: {THEME["border"]};
        --text-color: {THEME["text"]};
        --heading-color: {THEME["heading"]};
        --muted-color: {THEME["muted"]};
        --subtle-color: {THEME["subtle"]};
        --metric-color: {THEME["metric"]};
        --alert-bg: {THEME["alert"]};
        --hover-bg: {THEME["hover"]};
        --table-header: {THEME["table_header"]};
    }}

    /* --------------------------------------------------------
       MAIN APPLICATION
    -------------------------------------------------------- */

    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {{
        background-color: var(--app-bg) !important;
        color: var(--text-color) !important;
    }}

    [data-testid="stHeader"] {{
        background-color: var(--app-bg) !important;
    }}

    [data-testid="stToolbar"] {{
        background-color: var(--app-bg) !important;
    }}

    .main .block-container {{
        background-color: var(--app-bg) !important;
        color: var(--text-color) !important;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }}

    /* --------------------------------------------------------
       SIDEBAR
    -------------------------------------------------------- */

    section[data-testid="stSidebar"] {{
        background-color: var(--sidebar-bg) !important;
        border-right: 1px solid var(--border-color);
    }}

    section[data-testid="stSidebar"] > div {{
        background-color: var(--sidebar-bg) !important;
    }}

    section[data-testid="stSidebar"] * {{
        color: var(--text-color);
    }}

    /* --------------------------------------------------------
       HEADINGS
    -------------------------------------------------------- */

    h1, h2, h3, h4, h5, h6 {{
        color: var(--heading-color) !important;
    }}

    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span {{
        color: var(--text-color);
    }}

    p, label, .stCaption {{
        color: var(--text-color);
    }}

    [data-testid="stCaptionContainer"] p {{
        color: var(--subtle-color) !important;
    }}

    /* --------------------------------------------------------
       METRIC CARDS
    -------------------------------------------------------- */

    div[data-testid="stMetric"] {{
        background-color: var(--card-bg) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 12px;
        padding: 18px;
    }}

    div[data-testid="stMetricLabel"] p {{
        color: var(--muted-color) !important;
    }}

    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] > div {{
        color: var(--metric-color) !important;
    }}

    div[data-testid="stMetricDelta"] {{
        color: var(--text-color) !important;
    }}

    /* --------------------------------------------------------
       TEXT INPUTS
    -------------------------------------------------------- */

    div[data-testid="stTextInput"] input,
    div[data-testid="stNumberInput"] input,
    div[data-testid="stDateInput"] input,
    div[data-testid="stTextArea"] textarea {{
        background-color: var(--input-bg) !important;
        color: var(--text-color) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 8px !important;
    }}

    div[data-testid="stTextInput"] input::placeholder,
    div[data-testid="stTextArea"] textarea::placeholder {{
        color: var(--subtle-color) !important;
        opacity: 1;
    }}

    /* --------------------------------------------------------
       SELECT BOXES AND DROPDOWNS
    -------------------------------------------------------- */

    div[data-baseweb="select"] > div {{
        background-color: var(--input-bg) !important;
        color: var(--text-color) !important;
        border-color: var(--border-color) !important;
    }}

    div[data-baseweb="select"] span {{
        color: var(--text-color) !important;
    }}

    div[data-baseweb="popover"] {{
        background-color: var(--card-bg) !important;
    }}

    div[data-baseweb="menu"] {{
        background-color: var(--card-bg) !important;
    }}

    li[role="option"] {{
        background-color: var(--card-bg) !important;
        color: var(--text-color) !important;
    }}

    li[role="option"]:hover {{
        background-color: var(--hover-bg) !important;
    }}

    /* --------------------------------------------------------
       RADIO BUTTONS AND CHECKBOXES
    -------------------------------------------------------- */

    div[data-testid="stRadio"] label,
    div[data-testid="stCheckbox"] label {{
        color: var(--text-color) !important;
    }}

    div[data-testid="stRadio"] p {{
        color: var(--text-color) !important;
    }}

    /* --------------------------------------------------------
       EXPANDERS
    -------------------------------------------------------- */

    details {{
        background-color: var(--card-bg) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 10px !important;
    }}

    details summary {{
        color: var(--heading-color) !important;
    }}

    details summary p {{
        color: var(--heading-color) !important;
    }}

    details [data-testid="stExpanderDetails"] {{
        background-color: var(--card-bg) !important;
        color: var(--text-color) !important;
    }}

    /* --------------------------------------------------------
       ALERTS AND NOTIFICATIONS
    -------------------------------------------------------- */

    div[data-testid="stAlert"] {{
        border-radius: 10px;
    }}

    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span {{
        color: var(--text-color) !important;
    }}

    /* --------------------------------------------------------
       DATAFRAMES AND TABLES
    -------------------------------------------------------- */

    div[data-testid="stDataFrame"] {{
        border: 1px solid var(--border-color) !important;
        border-radius: 10px;
        overflow: hidden;
    }}

    div[data-testid="stTable"] {{
        background-color: var(--card-bg) !important;
    }}

    /* --------------------------------------------------------
       BUTTONS
    -------------------------------------------------------- */

    .stButton button {{
        background-color: var(--card-bg) !important;
        color: var(--text-color) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 8px;
    }}

    .stButton button:hover {{
        background-color: var(--hover-bg) !important;
        border-color: var(--subtle-color) !important;
        color: var(--heading-color) !important;
    }}

    /* --------------------------------------------------------
       DIVIDERS
    -------------------------------------------------------- */

    hr {{
        border-color: var(--border-color) !important;
    }}

    /* --------------------------------------------------------
       CODE BLOCKS
    -------------------------------------------------------- */

    code {{
        color: var(--heading-color) !important;
        background-color: var(--input-bg) !important;
    }}

    /* --------------------------------------------------------
       PLOTLY CHART CONTAINER
    -------------------------------------------------------- */

    div[data-testid="stPlotlyChart"] {{
        background-color: var(--card-bg) !important;
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 8px;
    }}

    /* --------------------------------------------------------
       FOOTER
    -------------------------------------------------------- */

    .ualif-footer {{
        text-align: center;
        padding: 20px 10px;
        color: var(--subtle-color);
    }}

    .ualif-footer h3 {{
        color: var(--heading-color) !important;
    }}

    .ualif-footer p {{
        color: var(--muted-color) !important;
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 5. LOAD DATASETS
# ============================================================

@st.cache_data
def load_data():

    intelligence = pd.read_csv(INTELLIGENCE_FILE)
    xai = pd.read_csv(XAI_FILE)
    recommendations = pd.read_csv(RECOMMENDATION_FILE)

    for dataframe in [intelligence, xai, recommendations]:

        if "unified_learner_id" in dataframe.columns:

            dataframe["unified_learner_id"] = (
                dataframe["unified_learner_id"]
                .astype(str)
                .str.strip()
            )

    return intelligence, xai, recommendations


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
        "Check that all processed datasets exist inside "
        "UALIF/dataset/processed."
    )

    st.stop()


try:

    intelligence, xai_data, recommendation_data = load_data()

except Exception as error:

    st.error(f"Unable to load UALIF datasets: {error}")
    st.stop()


# ============================================================
# 6. VALIDATE DATASETS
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


if "unified_learner_id" not in xai_data.columns:

    st.error(
        "The XAI dataset does not contain unified_learner_id."
    )

    st.stop()


if "unified_learner_id" not in recommendation_data.columns:

    st.error(
        "The recommendation dataset does not contain unified_learner_id."
    )

    st.stop()


# ============================================================
# 7. HELPER FUNCTIONS
# ============================================================

def safe_value(value, default="Not Available"):

    if pd.isna(value):
        return default

    return value


def safe_score(value):

    if pd.isna(value):
        return "N/A"

    try:
        return f"{float(value):.2f}"

    except (ValueError, TypeError):
        return str(value)


def apply_chart_theme(fig, height=500):

    fig.update_layout(
        template=THEME["plot_template"],
        paper_bgcolor=THEME["background"],
        plot_bgcolor=THEME["card"],
        font=dict(
            color=THEME["text"],
            family="Arial"
        ),
        title_font=dict(
            color=THEME["heading"]
        ),
        legend=dict(
            font=dict(color=THEME["text"])
        ),
        margin=dict(
            l=40,
            r=40,
            t=70,
            b=40
        ),
        height=height
    )

    return fig


# ============================================================
# 8. HEADER
# ============================================================

st.title("🎓 UALIF Learner Explorer")

st.markdown(
    """
    Explore an individual learner's multidimensional learning profile,
    analytical index scores, explainable insights and personalized
    learning recommendations.
    """
)

st.markdown("---")


# ============================================================
# 9. LEARNER SEARCH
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
# 10. RETRIEVE LEARNER RECORDS
# ============================================================

learner_records = intelligence[
    intelligence["unified_learner_id"] == selected_learner_id
]

if learner_records.empty:

    st.error("No learner record was found.")
    st.stop()


learner = learner_records.iloc[0]


learner_xai = xai_data[
    xai_data["unified_learner_id"] == selected_learner_id
]


learner_recommendations = recommendation_data[
    recommendation_data["unified_learner_id"] == selected_learner_id
].copy()


# ============================================================
# 11. UNIFIED LEARNER PROFILE
# ============================================================

st.markdown("---")

st.subheader("👤 Unified Learner Profile")

profile_col1, profile_col2, profile_col3 = st.columns(3)

with profile_col1:

    st.metric(
        "Learner ID",
        str(safe_value(learner.get("id_student")))
    )

    st.write("**Unified Learner ID**")
    st.code(selected_learner_id)


with profile_col2:

    st.write("**Course Module**")
    st.write(safe_value(learner.get("code_module")))

    st.write("**Course Presentation**")
    st.write(safe_value(learner.get("code_presentation")))


with profile_col3:

    st.write("**Final Result**")
    st.write(safe_value(learner.get("final_result")))

    st.write("**Learning Evidence Status**")
    st.write(safe_value(learner.get("learning_evidence_status")))


# ============================================================
# 12. COMPLETE LEARNER PROFILE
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

            value = safe_value(learner[field])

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
# 13. FOUR ANALYTICAL INDEX SCORES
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

        st.metric(
            label=index_name,
            value=safe_score(score)
        )

        st.caption(configuration["description"])


# ============================================================
# 14. INDEX EVIDENCE AVAILABILITY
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

        status = safe_value(learner.get(field))

        st.write(f"**{index_name}**")
        st.info(str(status))


# ============================================================
# 15. LEARNER INTELLIGENCE RADAR CHART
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
            line=dict(
                width=3
            ),
            fillcolor="rgba(59, 130, 246, 0.20)"
        )
    )

    fig_radar.update_layout(
        title="Multidimensional Learner Intelligence",
        polar=dict(
            bgcolor=THEME["card"],
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                gridcolor=THEME["grid"],
                linecolor=THEME["border"],
                tickfont=dict(color=THEME["muted"])
            ),
            angularaxis=dict(
                gridcolor=THEME["grid"],
                linecolor=THEME["border"],
                tickfont=dict(color=THEME["text"])
            )
        )
    )

    fig_radar = apply_chart_theme(fig_radar, height=500)

    st.plotly_chart(
        fig_radar,
        width="stretch"
    )

else:

    st.info(
        "At least three index scores are required for the radar chart."
    )


# ============================================================
# 16. EXPLAINABLE AI INSIGHTS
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
# 17. COMPONENT-LEVEL ANALYTICAL EVIDENCE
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

        st.info("No component-level analytical evidence is available.")

else:

    st.info("Component-level XAI evidence is unavailable.")


# ============================================================
# 18. PERSONALIZED RECOMMENDATIONS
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

    if "priority" in learner_recommendations.columns:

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
            safe_value(
                recommendation.get("priority"),
                "NOT ASSIGNED"
            )
        ).upper()

        category = safe_value(
            recommendation.get("category"),
            "General Recommendation"
        )

        with st.expander(
            f"{priority} PRIORITY | {category}"
        ):

            st.markdown("**Recommendation**")

            st.write(
                safe_value(
                    recommendation.get("recommendation")
                )
            )

            st.markdown("**Evidence-Based Rationale**")

            st.write(
                safe_value(
                    recommendation.get("evidence_based_rationale")
                )
            )

            st.markdown("**Interpretation Limitation**")

            st.write(
                safe_value(
                    recommendation.get("interpretation_limitation")
                )
            )

else:

    st.info(
        "No personalized recommendation records are available "
        "for this learner."
    )


# ============================================================
# 19. LEARNER EVIDENCE SUMMARY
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
        str(score_count)
        if pd.notna(score_count)
        else "N/A"
    )

with summary_col3:

    clicks = learner.get("total_clicks")

    st.metric(
        "Recorded VLE Clicks",
        f"{int(clicks):,}"
        if pd.notna(clicks)
        else "N/A"
    )


# ============================================================
# 20. RESEARCH INTERPRETATION
# ============================================================

st.markdown("---")

st.subheader("⚠️ Research Interpretation")

st.info(
    """
    **UALIF Interpretation Guidelines**

    - LPI measures relative assessment performance.
    - LPrI captures observed assessment progression.
    - LEI represents recorded digital learning engagement patterns.
    - LCI represents relative consistency in assessment performance.
    - Index scores are analytical measures, not academic grades.
    - Missing scores indicate insufficient evidence, not zero performance.
    - Recommendations are generated through predefined analytical rules.
    - The current implementation is a research prototype using OULAD data.
    """
)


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
