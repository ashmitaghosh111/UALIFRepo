import streamlit as st
import pandas as pd
import numpy as np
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
# 3. THEME CONFIGURATION
# ============================================================

st.sidebar.header("Dashboard Appearance")

theme_choice = st.sidebar.radio(
    "Select Theme",
    ["Dark", "Light"],
    horizontal=True,
    key="advanced_xai_theme"
)

THEMES = {
    "Dark": {
        "background": "#0E1117",
        "sidebar": "#161B27",
        "card": "#1C2638",
        "input": "#202B3D",
        "border": "#334155",
        "border_soft": "#273449",
        "text": "#E2E8F0",
        "heading": "#F8FAFC",
        "muted": "#CBD5E1",
        "subtle": "#94A3B8",
        "metric": "#FFFFFF",
        "alert": "#1C2638",
        "hover": "#263449",
        "table_header": "#263449",
        "grid": "#334155",
        "plot_template": "plotly_dark",
        "button_bg": "#263449",
        "button_text": "#F8FAFC",
        "code_bg": "#202B3D"
    },

    "Light": {
        "background": "#F1F5F9",
        "sidebar": "#FFFFFF",
        "card": "#FFFFFF",
        "input": "#FFFFFF",
        "border": "#CBD5E1",
        "border_soft": "#E2E8F0",
        "text": "#1E293B",
        "heading": "#0F172A",
        "muted": "#475569",
        "subtle": "#64748B",
        "metric": "#0F172A",
        "alert": "#FFFFFF",
        "hover": "#F1F5F9",
        "table_header": "#E2E8F0",
        "grid": "#E2E8F0",
        "plot_template": "plotly_white",
        "button_bg": "#FFFFFF",
        "button_text": "#0F172A",
        "code_bg": "#F1F5F9"
    }
}

THEME = THEMES[theme_choice]


# ============================================================
# 4. CONSISTENT CUSTOM STYLING
# ============================================================

st.markdown(
    f"""
    <style>

    :root {{
        --ualif-bg: {THEME["background"]};
        --ualif-sidebar: {THEME["sidebar"]};
        --ualif-card: {THEME["card"]};
        --ualif-input: {THEME["input"]};
        --ualif-border: {THEME["border"]};
        --ualif-border-soft: {THEME["border_soft"]};
        --ualif-text: {THEME["text"]};
        --ualif-heading: {THEME["heading"]};
        --ualif-muted: {THEME["muted"]};
        --ualif-subtle: {THEME["subtle"]};
        --ualif-metric: {THEME["metric"]};
        --ualif-alert: {THEME["alert"]};
        --ualif-hover: {THEME["hover"]};
        --ualif-button-bg: {THEME["button_bg"]};
        --ualif-button-text: {THEME["button_text"]};
        --ualif-code-bg: {THEME["code_bg"]};

        --ualif-border-width: 1px;
        --ualif-radius: 10px;
        --ualif-radius-small: 7px;
    }}

    /* ========================================================
       GLOBAL BACKGROUND
    ======================================================== */

    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {{
        background-color: var(--ualif-bg) !important;
        color: var(--ualif-text) !important;
    }}

    [data-testid="stHeader"] {{
        background-color: var(--ualif-bg) !important;
    }}

    /* ========================================================
       SIDEBAR
    ======================================================== */

    section[data-testid="stSidebar"] {{
        background-color: var(--ualif-sidebar) !important;
        border-right: var(--ualif-border-width) solid
            var(--ualif-border) !important;
    }}

    section[data-testid="stSidebar"] > div {{
        background-color: var(--ualif-sidebar) !important;
    }}

    /* ========================================================
       TEXT
    ======================================================== */

    h1, h2, h3, h4, h5, h6 {{
        color: var(--ualif-heading) !important;
    }}

    p, label, span, li {{
        color: var(--ualif-text);
    }}

    [data-testid="stMarkdownContainer"] p {{
        color: var(--ualif-text);
    }}

    [data-testid="stCaptionContainer"] p {{
        color: var(--ualif-subtle) !important;
    }}

    /* ========================================================
       METRIC CARDS
    ======================================================== */

    div[data-testid="stMetric"] {{
        background: var(--ualif-card) !important;
        border: var(--ualif-border-width) solid
            var(--ualif-border) !important;
        border-radius: var(--ualif-radius) !important;
        padding: 16px 18px !important;
        box-shadow: none !important;
    }}

    div[data-testid="stMetricLabel"] p {{
        color: var(--ualif-muted) !important;
    }}

    div[data-testid="stMetricValue"] {{
        color: var(--ualif-metric) !important;
    }}

    div[data-testid="stMetricDelta"] {{
        color: var(--ualif-muted) !important;
    }}

    /* ========================================================
       INPUTS AND SELECTORS
    ======================================================== */

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"] > div {{
        background-color: var(--ualif-input) !important;
        border: var(--ualif-border-width) solid
            var(--ualif-border) !important;
        border-radius: var(--ualif-radius-small) !important;
        box-shadow: none !important;
    }}

    div[data-baseweb="select"] *,
    div[data-baseweb="input"] input,
    textarea {{
        color: var(--ualif-text) !important;
    }}

    div[data-baseweb="select"] > div:focus-within,
    div[data-baseweb="input"] > div:focus-within,
    div[data-baseweb="textarea"] > div:focus-within {{
        border-color: var(--ualif-muted) !important;
        box-shadow: 0 0 0 1px var(--ualif-muted) !important;
    }}

    div[data-baseweb="popover"],
    div[data-baseweb="menu"] {{
        background-color: var(--ualif-card) !important;
        border: var(--ualif-border-width) solid
            var(--ualif-border) !important;
        border-radius: var(--ualif-radius-small) !important;
    }}

    div[data-baseweb="menu"] li {{
        color: var(--ualif-text) !important;
    }}

    /* ========================================================
       RADIO BUTTONS AND CHECKBOXES
    ======================================================== */

    div[data-testid="stRadio"] label,
    div[data-testid="stCheckbox"] label {{
        color: var(--ualif-text) !important;
    }}

    /* ========================================================
       BUTTONS
    ======================================================== */

    div.stButton > button,
    div.stDownloadButton > button {{
        background-color: var(--ualif-button-bg) !important;
        color: var(--ualif-button-text) !important;
        border: var(--ualif-border-width) solid
            var(--ualif-border) !important;
        border-radius: var(--ualif-radius-small) !important;
        box-shadow: none !important;
        transition: background-color 0.15s ease,
                    border-color 0.15s ease;
    }}

    div.stButton > button:hover,
    div.stDownloadButton > button:hover {{
        background-color: var(--ualif-hover) !important;
        border-color: var(--ualif-muted) !important;
        color: var(--ualif-heading) !important;
    }}

    /* ========================================================
       ALERTS
    ======================================================== */

    div[data-testid="stAlert"] {{
        background-color: var(--ualif-alert) !important;
        border: var(--ualif-border-width) solid
            var(--ualif-border) !important;
        border-radius: var(--ualif-radius) !important;
        box-shadow: none !important;
    }}

    /* ========================================================
       EXPANDERS
    ======================================================== */

    details[data-testid="stExpander"] {{
        background-color: var(--ualif-card) !important;
        border: var(--ualif-border-width) solid
            var(--ualif-border) !important;
        border-radius: var(--ualif-radius) !important;
        box-shadow: none !important;
    }}

    details[data-testid="stExpander"] summary {{
        color: var(--ualif-heading) !important;
    }}

    details[data-testid="stExpander"] summary:hover {{
        color: var(--ualif-heading) !important;
        background-color: var(--ualif-hover) !important;
    }}

    /* ========================================================
       DATAFRAMES AND TABLES
    ======================================================== */

    div[data-testid="stDataFrame"],
    div[data-testid="stTable"] {{
        border: var(--ualif-border-width) solid
            var(--ualif-border) !important;
        border-radius: var(--ualif-radius) !important;
        overflow: hidden !important;
        box-shadow: none !important;
    }}

    /* ========================================================
       PLOTLY CHARTS
    ======================================================== */

    div[data-testid="stPlotlyChart"] {{
        background: transparent !important;
        border: none !important;
        border-radius: 0 !important;
        padding: 0 !important;
        box-shadow: none !important;
    }}

    /* ========================================================
       DIVIDERS AND CODE
    ======================================================== */

    hr {{
        border: none !important;
        border-top: 1px solid
            var(--ualif-border-soft) !important;
    }}

    code {{
        background-color: var(--ualif-code-bg) !important;
        color: var(--ualif-text) !important;
        border-radius: 4px;
    }}

    /* ========================================================
       FOOTER
    ======================================================== */

    .ualif-footer {{
        background-color: var(--ualif-card);
        border: var(--ualif-border-width) solid
            var(--ualif-border);
        border-radius: var(--ualif-radius);
        padding: 22px;
        margin-top: 20px;
        text-align: center;
        box-shadow: none;
    }}

    .ualif-footer h3 {{
        color: var(--ualif-heading) !important;
        margin-bottom: 8px;
    }}

    .ualif-footer p {{
        color: var(--ualif-muted) !important;
        margin: 4px 0;
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 5. SHARED HELPER FUNCTIONS
# ============================================================

def apply_chart_theme(fig, height=450):
    """Apply the selected dashboard theme to a Plotly figure."""

    fig.update_layout(
        template=THEME["plot_template"],
        paper_bgcolor=THEME["background"],
        plot_bgcolor=THEME["card"],
        font=dict(
            color=THEME["text"],
            size=12
        ),
        title=dict(
            font=dict(
                color=THEME["heading"],
                size=18
            )
        ),
        legend=dict(
            font=dict(color=THEME["text"]),
            bgcolor=THEME["card"]
        ),
        hoverlabel=dict(
            bgcolor=THEME["card"],
            font=dict(color=THEME["text"])
        ),
        xaxis=dict(
            title_font=dict(color=THEME["muted"]),
            tickfont=dict(color=THEME["text"]),
            gridcolor=THEME["grid"],
            zerolinecolor=THEME["grid"],
            linecolor=THEME["border"]
        ),
        yaxis=dict(
            title_font=dict(color=THEME["muted"]),
            tickfont=dict(color=THEME["text"]),
            gridcolor=THEME["grid"],
            zerolinecolor=THEME["grid"],
            linecolor=THEME["border"]
        ),
        height=height,
        margin=dict(
            l=35,
            r=25,
            t=65,
            b=45
        )
    )

    return fig


def display_value(value, decimals=2):
    """Format values safely for display."""

    if pd.isna(value):
        return "N/A"

    try:
        numeric_value = float(value)

        if np.isfinite(numeric_value):
            return f"{numeric_value:.{decimals}f}"

    except (TypeError, ValueError):
        pass

    return str(value)


def numeric_value(value):
    """Convert a value to a finite float or return None."""

    try:
        converted = float(value)

        if np.isfinite(converted):
            return converted

    except (TypeError, ValueError):
        pass

    return None


def display_metric(label, value, decimals=2):
    """Display a metric with safe formatting."""

    formatted = display_value(value, decimals)

    st.metric(
        label,
        formatted
    )


# ============================================================
# 6. LOAD DATASETS
# ============================================================

@st.cache_data
def load_data():
    xai = pd.read_csv(XAI_FILE)

    intelligence = pd.read_csv(INTELLIGENCE_FILE)

    recommendations = pd.read_csv(RECOMMENDATION_FILE)

    for frame in [xai, intelligence, recommendations]:

        if "unified_learner_id" in frame.columns:
            frame["unified_learner_id"] = (
                frame["unified_learner_id"]
                .astype(str)
            )

    return xai, intelligence, recommendations


required_files = [
    XAI_FILE,
    INTELLIGENCE_FILE,
    RECOMMENDATION_FILE
]

missing_files = [
    file
    for file in required_files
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
# 7. REQUIRED COLUMN VALIDATION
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


if "unified_learner_id" not in intelligence.columns:
    st.error(
        "The intelligence dataset is missing unified_learner_id."
    )
    st.stop()


if "unified_learner_id" not in recommendations.columns:
    st.error(
        "The recommendation dataset is missing unified_learner_id."
    )
    st.stop()


if xai_data.empty:
    st.error("The XAI dataset contains no records.")
    st.stop()


# ============================================================
# 8. INDEX CONFIGURATION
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
# 9. HEADER
# ============================================================

st.title("🔍 UALIF Advanced Explainable AI")

st.markdown(
    """
    Understand the analytical reasoning behind UALIF learner intelligence
    scores through transparent, evidence-based explanations.

    This module connects index outputs with their underlying analytical
    components and associated interpretation limitations.
    """
)

st.markdown("---")


# ============================================================
# 10. LEARNER SEARCH
# ============================================================

st.sidebar.markdown("---")
st.sidebar.header("Learner Selection")

learner_ids = sorted(
    xai_data["unified_learner_id"]
    .dropna()
    .unique()
    .tolist()
)

search_text = st.sidebar.text_input(
    "Search Unified Learner ID",
    placeholder="Example: 11391_AAA_2013J",
    key="xai_learner_search"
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
    matching_ids,
    key="xai_selected_learner"
)


# ============================================================
# 11. RETRIEVE LEARNER DATA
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
# 12. LEARNER INFORMATION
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
# 13. INDEX SCORE OVERVIEW
# ============================================================

st.markdown("---")

st.subheader("🧠 Explainable Index Overview")

score_columns = st.columns(4)

for position, index_name in enumerate(INDEX_CONFIG):

    score_column = INDEX_CONFIG[index_name]["score"]

    score = xai.get(score_column)

    with score_columns[position]:

        display_metric(
            index_name,
            score
        )

        st.caption(
            INDEX_CONFIG[index_name]["name"]
        )


# ============================================================
# 14. SELECT INDEX
# ============================================================

st.markdown("---")

st.subheader("Explore Index Explanation")

selected_index = st.selectbox(
    "Select Index for Explainability Analysis",
    list(INDEX_CONFIG.keys()),
    key="xai_selected_index"
)

configuration = INDEX_CONFIG[selected_index]

score = xai.get(configuration["score"])

explanation = xai.get(configuration["explanation"])


# ============================================================
# 15. SELECTED INDEX EXPLANATION
# ============================================================

st.markdown(
    f"### {configuration['name']}"
)

if pd.notna(score):
    st.metric(
        "Analytical Index Score",
        f"{display_value(score)}/100"
    )
else:
    st.warning(
        "The selected index score is unavailable because "
        "the required evidence is insufficient."
    )


if pd.notna(explanation) and str(explanation).strip():
    st.info(str(explanation))
else:
    st.info(
        "No explanation is available for this index."
    )


# ============================================================
# 16. COMPONENT-LEVEL EVIDENCE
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
        use_container_width=True,
        hide_index=True
    )

else:
    st.info(
        "No component-level evidence is available."
    )


# ============================================================
# 17. LEI CONTRIBUTION VISUALIZATION
# ============================================================

if selected_index == "LEI":

    st.markdown("---")

    st.subheader("LEI Component Contributions")

    lei_components = [
        "engagement_volume",
        "activity_breadth",
        "activity_evenness"
    ]

    lei_labels = [
        "Engagement Volume",
        "Activity Breadth",
        "Activity Evenness"
    ]

    lei_values = [
        numeric_value(xai.get(component))
        for component in lei_components
    ]

    if all(value is not None for value in lei_values):

        contribution_values = [
            value / 3
            for value in lei_values
        ]

        fig_lei = go.Figure()

        fig_lei.add_trace(
            go.Bar(
                x=lei_labels,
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
            yaxis_title="Contribution to LEI Score"
        )

        fig_lei = apply_chart_theme(
            fig_lei,
            height=450
        )

        st.plotly_chart(
            fig_lei,
            use_container_width=True
        )

        st.caption(
            "Each component contributes one-third of the LEI score. "
            "These values are calculated using the provisional "
            "equal-weight formulation."
        )

    else:
        st.info(
            "LEI component contributions cannot be displayed because "
            "one or more component values are unavailable."
        )


# ============================================================
# 18. LCI CONTRIBUTION VISUALIZATION
# ============================================================

if selected_index == "LCI":

    st.markdown("---")

    st.subheader("LCI Component Contributions")

    relative_contribution = numeric_value(
        xai.get("relative_component_contribution")
    )

    temporal_contribution = numeric_value(
        xai.get("temporal_component_contribution")
    )

    if (
        relative_contribution is not None
        and temporal_contribution is not None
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
                textposition="outside",
                name="Component Contribution"
            )
        )

        fig_lci.update_layout(
            title="LCI Component Contributions",
            yaxis_title="Contribution to LCI Score"
        )

        fig_lci = apply_chart_theme(
            fig_lci,
            height=450
        )

        st.plotly_chart(
            fig_lci,
            use_container_width=True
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
# 19. LPI EVIDENCE VISUALIZATION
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
            display_metric(
                label,
                value
            )

    st.caption(
        "LPI is based on relative assessment performance. "
        "Average score and evidence counts are contextual "
        "information, not additional formula components."
    )


# ============================================================
# 20. LPrI PROGRESSION VISUALIZATION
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

        value = numeric_value(xai.get(field))

        if value is not None:

            progression_data.append({
                "Metric": label,
                "Value": value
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
            textposition="outside",
            cliponaxis=False
        )

        fig_progression = apply_chart_theme(
            fig_progression,
            height=450
        )

        st.plotly_chart(
            fig_progression,
            use_container_width=True
        )

    else:
        st.info(
            "No numeric progression evidence is available."
        )

    st.caption(
        "LPrI combines normalized net progression and improvement "
        "frequency. These evidence fields are not all direct "
        "formula components."
    )


# ============================================================
# 21. UNIFIED LEARNER EXPLANATION
# ============================================================

st.markdown("---")

st.subheader("🌐 Unified Learner Intelligence Explanation")

unified_explanation = xai.get(
    "UALIF_unified_explanation"
)

if (
    pd.notna(unified_explanation)
    and str(unified_explanation).strip()
):
    st.success(str(unified_explanation))

else:
    st.info(
        "Unified explanation is unavailable."
    )


# ============================================================
# 22. EVIDENCE SUFFICIENCY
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
    use_container_width=True,
    hide_index=True
)


# ============================================================
# 23. INTERPRETATION LIMITATIONS
# ============================================================

st.markdown("---")

st.subheader("⚠️ Interpretation Limitations")

limitations = xai.get(
    "interpretation_limitations"
)

if pd.notna(limitations) and str(limitations).strip():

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

    if pd.notna(value) and str(value).strip():

        st.write(f"**{label}:** {value}")


# ============================================================
# 24. RECOMMENDATION CONNECTION
# ============================================================

st.markdown("---")

st.subheader("💡 Evidence-to-Recommendation Connection")

if not learner_recommendations.empty:

    st.write(
        "Recommendations generated for the selected learner:"
    )

    for _, row in learner_recommendations.iterrows():

        priority = row.get("priority", "N/A")
        category = row.get("category", "Recommendation")

        if pd.isna(priority):
            priority = "N/A"

        if pd.isna(category):
            category = "Recommendation"

        with st.expander(
            f"{priority} | {category}"
        ):

            st.markdown("**Recommendation**")

            recommendation_text = row.get(
                "recommendation",
                "N/A"
            )

            st.write(
                recommendation_text
                if pd.notna(recommendation_text)
                else "N/A"
            )

            st.markdown("**Evidence-Based Rationale**")

            rationale = row.get(
                "evidence_based_rationale",
                "N/A"
            )

            st.write(
                rationale
                if pd.notna(rationale)
                else "N/A"
            )

            st.markdown("**Interpretation Limitation**")

            limitation = row.get(
                "interpretation_limitation",
                "N/A"
            )

            st.write(
                limitation
                if pd.notna(limitation)
                else "N/A"
            )

else:

    st.info(
        "No recommendations are available for this learner."
    )


# ============================================================
# 25. DOWNLOAD XAI REPORT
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

report = learner_xai[
    available_report_columns
].copy()

st.download_button(
    label="Download Learner XAI Report",
    data=report.to_csv(index=False).encode("utf-8"),
    file_name=f"UALIF_XAI_{selected_learner}.csv",
    mime="text/csv",
    use_container_width=True
)


# ============================================================
# 26. RESEARCH DISCLAIMER
# ============================================================

st.markdown("---")

st.info(
    """
    **Research Note**

    UALIF currently uses a transparent, rule-based explainability
    approach. The explanations describe the underlying analytical
    features, index calculations and evidence availability.

    This implementation does not claim to use SHAP, LIME or a trained
    machine-learning explanation model.

    The displayed indices are exploratory research measures and
    should not be interpreted as validated academic grades,
    causal explanations or direct measures of learning effectiveness.
    """
)


# ============================================================
# 27. FOOTER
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
