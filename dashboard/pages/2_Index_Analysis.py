
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="UALIF | Index Analysis",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / "dataset" / "processed"
INTELLIGENCE_FILE = DATA_PATH / "unified_learner_intelligence.csv"


# ============================================================
# 3. THEME CONFIGURATION
# ============================================================

st.sidebar.markdown("## ⚙️ Dashboard Settings")

theme_choice = st.sidebar.radio(
    "Dashboard Appearance",
    ["Dark", "Light"],
    horizontal=True,
    key="index_analysis_theme"
)

THEMES = {
    "Dark": {
        "background": "#0E1117",
        "sidebar": "#151B27",
        "card": "#192333",
        "input": "#202B3D",
        "border": "#344155",
        "border_soft": "#29364A",
        "text": "#E2E8F0",
        "heading": "#F8FAFC",
        "muted": "#CBD5E1",
        "subtle": "#94A3B8",
        "metric": "#FFFFFF",
        "alert": "#1E293B",
        "hover": "#263449",
        "table_header": "#263449",
        "grid": "#344155",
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
        "alert": "#F8FAFC",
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
# 4. GLOBAL THEME STYLING
# ============================================================

st.markdown(
    f"""
    <style>

    :root {{
        --app-bg: {THEME["background"]};
        --sidebar-bg: {THEME["sidebar"]};
        --card-bg: {THEME["card"]};
        --input-bg: {THEME["input"]};
        --border-color: {THEME["border"]};
        --border-soft: {THEME["border_soft"]};
        --text-color: {THEME["text"]};
        --heading-color: {THEME["heading"]};
        --muted-color: {THEME["muted"]};
        --subtle-color: {THEME["subtle"]};
        --metric-color: {THEME["metric"]};
        --alert-bg: {THEME["alert"]};
        --hover-bg: {THEME["hover"]};
        --table-header: {THEME["table_header"]};
        --button-bg: {THEME["button_bg"]};
        --button-text: {THEME["button_text"]};
        --code-bg: {THEME["code_bg"]};
    }}

    /* ========================================================
       GLOBAL BACKGROUND AND TOP HEADER
    ======================================================== */

    html,
    body,
    [data-testid="stApp"],
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {{
        background: var(--app-bg) !important;
        color: var(--text-color) !important;
    }}

    header[data-testid="stHeader"] {{
        background: var(--app-bg) !important;
        background-color: var(--app-bg) !important;
        border: none !important;
        box-shadow: none !important;
    }}

    [data-testid="stToolbar"] {{
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }}

    [data-testid="stDecoration"] {{
        display: none !important;
    }}

    header[data-testid="stHeader"] button,
    header[data-testid="stHeader"] svg {{
        color: var(--text-color) !important;
        fill: var(--text-color) !important;
    }}

    .main .block-container {{
        background: var(--app-bg) !important;
        color: var(--text-color) !important;
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
        max-width: 1500px;
    }}

    /* ========================================================
       SIDEBAR
    ======================================================== */

    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div {{
        background: var(--sidebar-bg) !important;
    }}

    section[data-testid="stSidebar"] {{
        border-right: 1px solid var(--border-soft) !important;
        box-shadow: none !important;
    }}

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span {{
        color: var(--text-color) !important;
    }}

    /* ========================================================
       HEADINGS AND TEXT
    ======================================================== */

    h1, h2, h3, h4, h5, h6 {{
        color: var(--heading-color) !important;
    }}

    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {{
        color: var(--text-color) !important;
    }}

    [data-testid="stCaptionContainer"] p {{
        color: var(--subtle-color) !important;
    }}

    label {{
        color: var(--text-color) !important;
    }}

    /* ========================================================
       DIVIDERS
    ======================================================== */

    hr {{
        border: none !important;
        border-top: 1px solid var(--border-soft) !important;
        margin-top: 1.3rem !important;
        margin-bottom: 1.3rem !important;
    }}

    /* ========================================================
       METRIC CARDS
    ======================================================== */

    div[data-testid="stMetric"] {{
        background: var(--card-bg) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 12px !important;
        padding: 18px 20px !important;
        box-shadow: none !important;
        outline: none !important;
    }}

    div[data-testid="stMetricLabel"],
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

    /* ========================================================
       TEXT INPUTS
    ======================================================== */

    div[data-testid="stTextInput"] input,
    div[data-testid="stNumberInput"] input,
    div[data-testid="stTextArea"] textarea {{
        background: var(--input-bg) !important;
        color: var(--text-color) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 8px !important;
        box-shadow: none !important;
        outline: none !important;
    }}

    div[data-testid="stTextInput"] input:focus,
    div[data-testid="stNumberInput"] input:focus,
    div[data-testid="stTextArea"] textarea:focus {{
        border-color: var(--subtle-color) !important;
        box-shadow: 0 0 0 1px var(--subtle-color) !important;
    }}

    div[data-testid="stTextInput"] input::placeholder,
    div[data-testid="stTextArea"] textarea::placeholder {{
        color: var(--subtle-color) !important;
        opacity: 1 !important;
    }}

    /* ========================================================
       SELECT BOXES AND MULTISELECT
    ======================================================== */

    div[data-baseweb="select"] > div {{
        background: var(--input-bg) !important;
        color: var(--text-color) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 8px !important;
        box-shadow: none !important;
    }}

    div[data-baseweb="select"] span,
    div[data-baseweb="select"] input {{
        color: var(--text-color) !important;
    }}

    div[data-baseweb="popover"],
    div[data-baseweb="menu"] {{
        background: var(--card-bg) !important;
        color: var(--text-color) !important;
        border: 1px solid var(--border-color) !important;
        box-shadow: none !important;
    }}

    li[role="option"] {{
        background: var(--card-bg) !important;
        color: var(--text-color) !important;
    }}

    li[role="option"]:hover {{
        background: var(--hover-bg) !important;
    }}

    span[data-baseweb="tag"] {{
        background: var(--hover-bg) !important;
        color: var(--text-color) !important;
        border: 1px solid var(--border-soft) !important;
        border-radius: 6px !important;
    }}

    span[data-baseweb="tag"] span {{
        color: var(--text-color) !important;
    }}

    /* ========================================================
       RADIO BUTTONS AND CHECKBOXES
    ======================================================== */

    div[data-testid="stRadio"] label,
    div[data-testid="stCheckbox"] label,
    div[data-testid="stRadio"] p,
    div[data-testid="stCheckbox"] p {{
        color: var(--text-color) !important;
    }}

    /* ========================================================
       ALERTS
    ======================================================== */

    div[data-testid="stAlert"] {{
        background: var(--alert-bg) !important;
        border: 1px solid var(--border-soft) !important;
        border-radius: 10px !important;
        box-shadow: none !important;
    }}

    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span {{
        color: var(--text-color) !important;
    }}

    /* ========================================================
       DATA TABLES
    ======================================================== */

    div[data-testid="stDataFrame"] {{
        border: 1px solid var(--border-color) !important;
        border-radius: 10px !important;
        overflow: hidden !important;
        box-shadow: none !important;
    }}

    div[data-testid="stTable"] {{
        background: var(--card-bg) !important;
        color: var(--text-color) !important;
    }}

    /* ========================================================
       BUTTONS
    ======================================================== */

    .stButton button,
    .stDownloadButton button {{
        background: var(--button-bg) !important;
        color: var(--button-text) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 8px !important;
        box-shadow: none !important;
        font-weight: 600;
    }}

    .stButton button:hover,
    .stDownloadButton button:hover {{
        background: var(--hover-bg) !important;
        color: var(--heading-color) !important;
        border-color: var(--subtle-color) !important;
    }}

    /* ========================================================
       CODE BLOCKS
    ======================================================== */

    code {{
        background: var(--code-bg) !important;
        color: var(--heading-color) !important;
        border-radius: 4px;
    }}

    /* ========================================================
       PLOTLY CHARTS
       Remove unnecessary outer borders.
    ======================================================== */

    div[data-testid="stPlotlyChart"] {{
        background: var(--app-bg) !important;
        border: none !important;
        border-radius: 0 !important;
        padding: 0 !important;
        box-shadow: none !important;
        outline: none !important;
    }}

    div[data-testid="stPlotlyChart"] > div {{
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }}

    div[data-testid="stPlotlyChart"] iframe {{
        border: none !important;
    }}

    /* ========================================================
       EXPANDERS
    ======================================================== */

    div[data-testid="stExpander"] {{
        background: var(--card-bg) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 10px !important;
        box-shadow: none !important;
    }}

    div[data-testid="stExpander"] summary {{
        background: var(--card-bg) !important;
        color: var(--heading-color) !important;
    }}

    div[data-testid="stExpander"] summary:hover {{
        background: var(--hover-bg) !important;
    }}

    /* ========================================================
       FOOTER
    ======================================================== */

    .ualif-footer {{
        text-align: center;
        padding: 20px 10px;
        color: var(--subtle-color);
        border-top: 1px solid var(--border-soft);
        margin-top: 20px;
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
# 5. PLOTLY THEME FUNCTION
# ============================================================

def apply_chart_theme(fig, height=450):

    fig.update_layout(
        template=THEME["plot_template"],
        paper_bgcolor=THEME["card"],
        plot_bgcolor=THEME["card"],

        font=dict(
            color=THEME["text"],
            family="Arial",
            size=12
        ),

        title=dict(
            font=dict(
                color=THEME["heading"],
                size=17
            )
        ),

        legend=dict(
            font=dict(color=THEME["text"]),
            bgcolor="rgba(0,0,0,0)"
        ),

        hoverlabel=dict(
            bgcolor=THEME["input"],
            bordercolor=THEME["border"],
            font=dict(color=THEME["text"])
        ),

        margin=dict(
            l=45,
            r=35,
            t=75,
            b=50
        ),

        height=height
    )

    fig.update_xaxes(
        title_font=dict(color=THEME["heading"]),
        tickfont=dict(color=THEME["muted"]),
        gridcolor=THEME["grid"],
        zerolinecolor=THEME["border"],
        linecolor=THEME["border"]
    )

    fig.update_yaxes(
        title_font=dict(color=THEME["heading"]),
        tickfont=dict(color=THEME["muted"]),
        gridcolor=THEME["grid"],
        zerolinecolor=THEME["border"],
        linecolor=THEME["border"]
    )

    return fig


# ============================================================
# 6. LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    df = pd.read_csv(INTELLIGENCE_FILE)

    score_columns = [
        "LPI_score",
        "LPrI_score",
        "LEI_score",
        "LCI_score"
    ]

    for column in score_columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    return df


if not INTELLIGENCE_FILE.exists():

    st.error(f"Dataset not found: {INTELLIGENCE_FILE}")

    st.info(
        "Check that unified_learner_intelligence.csv "
        "exists inside dataset/processed."
    )

    st.stop()


try:

    df = load_data()

except Exception as error:

    st.error(f"Unable to load dataset: {error}")
    st.stop()


# ============================================================
# 7. VALIDATE REQUIRED COLUMNS
# ============================================================

required_columns = [
    "unified_learner_id",
    "code_module",
    "code_presentation",
    "LPI_score",
    "LPrI_score",
    "LEI_score",
    "LCI_score"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    st.error(
        f"Missing required dataset columns: {missing_columns}"
    )

    st.stop()


if df.empty:

    st.error("The intelligence dataset contains no records.")
    st.stop()


# ============================================================
# 8. INDEX CONFIGURATION
# ============================================================

INDEX_CONFIG = {

    "LPI": {
        "column": "LPI_score",
        "full_name": "Learning Performance Index",
        "description": (
            "Measures relative assessment performance "
            "within the relevant module-presentation-assessment "
            "cohort."
        ),
        "interpretation": (
            "A higher score indicates stronger relative "
            "assessment performance within the comparison cohort."
        ),
        "evidence": "Assessment performance records"
    },

    "LPrI": {
        "column": "LPrI_score",
        "full_name": "Learning Progression Index",
        "description": (
            "Captures observed progression through assessment "
            "performance changes across distinct assessment dates."
        ),
        "interpretation": (
            "A higher score indicates stronger relative progression "
            "evidence within the relevant course-presentation cohort."
        ),
        "evidence": "At least three distinct assessment dates"
    },

    "LEI": {
        "column": "LEI_score",
        "full_name": "Learning Engagement Index",
        "description": (
            "Combines recorded engagement volume, activity breadth "
            "and activity evenness."
        ),
        "interpretation": (
            "A higher score indicates a higher recorded engagement "
            "pattern according to the prototype's selected formula."
        ),
        "evidence": "Virtual Learning Environment interactions"
    },

    "LCI": {
        "column": "LCI_score",
        "full_name": "Learning Consistency Index",
        "description": (
            "Measures relative stability in assessment performance "
            "across observed assessment dates."
        ),
        "interpretation": (
            "A higher score indicates greater relative performance "
            "stability, not necessarily higher achievement."
        ),
        "evidence": "At least two assessment dates with valid evidence"
    }
}


# ============================================================
# 9. HEADER
# ============================================================

st.title("📊 UALIF Index Analysis Dashboard")

st.markdown(
    """
    An analytical workspace for examining the four dimensions of
    learning intelligence: performance, progression, engagement
    and consistency.
    """
)

st.markdown("---")


# ============================================================
# 10. SIDEBAR FILTERS
# ============================================================

st.sidebar.header("Analysis Filters")

modules = sorted(
    df["code_module"].dropna().unique().tolist()
)

selected_modules = st.sidebar.multiselect(
    "Select Course Modules",
    modules,
    default=modules
)

presentations = sorted(
    df["code_presentation"].dropna().unique().tolist()
)

selected_presentations = st.sidebar.multiselect(
    "Select Course Presentations",
    presentations,
    default=presentations
)

filtered_df = df[
    df["code_module"].isin(selected_modules)
    &
    df["code_presentation"].isin(selected_presentations)
].copy()


if filtered_df.empty:

    st.warning(
        "No learner records match the selected filters."
    )

    st.stop()


st.sidebar.markdown("---")

st.sidebar.caption(
    "UALIF Research Prototype | OULAD Dataset"
)


# ============================================================
# 11. OVERALL ANALYTICAL COVERAGE
# ============================================================

st.subheader("Overall Index Coverage")

coverage_columns = st.columns(4)

for position, (index_name, config) in enumerate(
    INDEX_CONFIG.items()
):

    column = config["column"]

    available = filtered_df[column].notna().sum()

    percentage = (
        available / len(filtered_df) * 100
        if len(filtered_df) > 0 else 0
    )

    with coverage_columns[position]:

        st.metric(
            label=index_name,
            value=f"{available:,}",
            delta=f"{percentage:.2f}% available"
        )

        st.caption(config["full_name"])


st.markdown("---")


# ============================================================
# 12. SELECT INDEX FOR DETAILED ANALYSIS
# ============================================================

st.subheader("Explore Analytical Dimensions")

selected_index = st.selectbox(
    "Select an analytical index",
    list(INDEX_CONFIG.keys())
)

config = INDEX_CONFIG[selected_index]
score_column = config["column"]

index_df = filtered_df[
    filtered_df[score_column].notna()
].copy()


if index_df.empty:

    st.warning(
        f"No {selected_index} scores are available "
        "for the selected filters."
    )

    st.stop()


scores = index_df[score_column]


# ============================================================
# 13. INDEX DESCRIPTION
# ============================================================

st.markdown(f"### {config['full_name']}")

st.info(config["description"])

st.caption(
    f"Primary evidence: {config['evidence']}"
)


# ============================================================
# 14. INDEX STATISTICS
# ============================================================

st.subheader("Index Statistical Summary")

metric1, metric2, metric3, metric4, metric5 = st.columns(5)

with metric1:

    st.metric(
        "Available Records",
        f"{len(scores):,}"
    )

with metric2:

    st.metric(
        "Mean Score",
        f"{scores.mean():.2f}"
    )

with metric3:

    st.metric(
        "Median Score",
        f"{scores.median():.2f}"
    )

with metric4:

    st.metric(
        "Standard Deviation",
        f"{scores.std():.2f}"
        if len(scores) > 1 else "N/A"
    )

with metric5:

    st.metric(
        "Score Range",
        f"{scores.min():.1f}–{scores.max():.1f}"
    )


st.markdown("---")


# ============================================================
# 15. SCORE DISTRIBUTION
# ============================================================

st.subheader("Score Distribution")

col1, col2 = st.columns(2)

with col1:

    fig_hist = px.histogram(
        index_df,
        x=score_column,
        nbins=30,
        title=f"{selected_index} Score Distribution",
        labels={
            score_column: "Index Score"
        },
        marginal="box"
    )

    fig_hist = apply_chart_theme(
        fig_hist,
        height=430
    )

    st.plotly_chart(
        fig_hist,
        width="stretch",
        theme=None
    )


with col2:

    fig_box = px.box(
        index_df,
        y=score_column,
        points="outliers",
        title=f"{selected_index} Score Spread"
    )

    fig_box = apply_chart_theme(
        fig_box,
        height=430
    )

    st.plotly_chart(
        fig_box,
        width="stretch",
        theme=None
    )


st.markdown("---")


# ============================================================
# 16. COURSE-WISE COMPARISON
# ============================================================

st.subheader("Course-Wise Index Comparison")

course_summary = (
    index_df
    .groupby("code_module")[score_column]
    .agg(
        Mean="mean",
        Median="median",
        Learners="count"
    )
    .reset_index()
)

fig_course = px.bar(
    course_summary,
    x="code_module",
    y="Mean",
    text="Mean",
    title=f"Average {selected_index} by Course Module",
    labels={
        "code_module": "Course Module",
        "Mean": "Average Index Score"
    }
)

fig_course.update_traces(
    texttemplate="%{text:.2f}",
    textposition="outside",
    textfont=dict(color=THEME["text"])
)

fig_course.update_layout(
    yaxis_range=[0, 110]
)

fig_course = apply_chart_theme(
    fig_course,
    height=450
)

st.plotly_chart(
    fig_course,
    width="stretch",
    theme=None
)


# ============================================================
# 17. COURSE-PRESENTATION COMPARISON
# ============================================================

st.subheader("Course Presentation Analysis")

presentation_summary = (
    index_df
    .groupby(
        ["code_module", "code_presentation"]
    )[score_column]
    .agg(
        Mean="mean",
        Median="median",
        Learners="count"
    )
    .reset_index()
)

presentation_summary["Course Cohort"] = (
    presentation_summary["code_module"].astype(str)
    + " - "
    + presentation_summary["code_presentation"].astype(str)
)

fig_presentation = px.bar(
    presentation_summary,
    x="Course Cohort",
    y="Mean",
    color="code_module",
    title=f"{selected_index} Across Course Presentations",
    hover_data=["Learners", "Median"],
    labels={
        "Mean": "Average Index Score",
        "Course Cohort": "Course Presentation"
    }
)

fig_presentation.update_layout(
    xaxis_tickangle=-45,
    yaxis_range=[0, 110]
)

fig_presentation = apply_chart_theme(
    fig_presentation,
    height=500
)

st.plotly_chart(
    fig_presentation,
    width="stretch",
    theme=None
)


# ============================================================
# 18. INDEX SCORE DISTRIBUTION BY COURSE
# ============================================================

st.subheader("Distribution Across Course Cohorts")

fig_cohort_box = px.box(
    index_df,
    x="code_module",
    y=score_column,
    color="code_presentation",
    title=f"{selected_index} Distribution by Course and Presentation",
    labels={
        "code_module": "Course Module",
        "code_presentation": "Presentation",
        score_column: "Index Score"
    }
)

fig_cohort_box = apply_chart_theme(
    fig_cohort_box,
    height=500
)

st.plotly_chart(
    fig_cohort_box,
    width="stretch",
    theme=None
)


# ============================================================
# 19. INDEX SCORE EVIDENCE TABLE
# ============================================================

st.markdown("---")

st.subheader("Learner-Level Index Records")

display_columns = [
    "unified_learner_id",
    "code_module",
    "code_presentation",
    score_column
]

available_display_columns = [
    column
    for column in display_columns
    if column in index_df.columns
]

st.dataframe(
    index_df[available_display_columns].sort_values(
        score_column,
        ascending=False
    ),
    width="stretch",
    hide_index=True
)


# ============================================================
# 20. INDEX INTERPRETATION
# ============================================================

st.markdown("---")

st.subheader("Research Interpretation")

st.info(config["interpretation"])

st.warning("""
The index scores are exploratory analytical measures developed
within the UALIF research prototype. They are not validated
academic grades or direct measures of learning effectiveness.

Comparisons should account for the index's normalization method,
evidence requirements and course context.
""")


# ============================================================
# 21. DOWNLOAD ANALYTICAL RESULTS
# ============================================================

st.markdown("---")

st.subheader("Export Analysis")

csv_data = index_df[available_display_columns].to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Selected Index Records",
    data=csv_data,
    file_name=f"UALIF_{selected_index}_Analysis.csv",
    mime="text/csv",
    width="stretch"
)


# ============================================================
# 22. FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    "### 🎓 UALIF – Unified Adaptive Learning Intelligence Framework"
)

st.caption(
    "Learning Performance Analysis in Digital Education"
)

st.caption(
    "Index Analysis | Research Prototype | OULAD Dataset"
)