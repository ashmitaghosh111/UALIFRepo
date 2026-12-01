
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="UALIF | Recommendation Analytics",
    page_icon="🎯",
    layout="wide"
)


# ============================================================
# 2. THEME CONFIGURATION
# ============================================================

st.sidebar.header("Dashboard Appearance")

theme_choice = st.sidebar.radio(
    "Select Theme",
    ["Dark", "Light"],
    horizontal=True,
    key="recommendation_theme"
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
        "table_header": "#263449",
        "hover": "#263449",
        "grid": "#344155",
        "plot_template": "plotly_dark",
        "button_bg": "#263449",
        "button_text": "#F8FAFC",
        "alert_bg": "#1E293B",
        "success_bg": "#163528",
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
        "table_header": "#E2E8F0",
        "hover": "#F1F5F9",
        "grid": "#E2E8F0",
        "plot_template": "plotly_white",
        "button_bg": "#FFFFFF",
        "button_text": "#0F172A",
        "alert_bg": "#F8FAFC",
        "success_bg": "#ECFDF5",
        "code_bg": "#F1F5F9"
    }
}

THEME = THEMES[theme_choice]


# ============================================================
# 3. GLOBAL STYLING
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
        --ualif-table-header: {THEME["table_header"]};
        --ualif-hover: {THEME["hover"]};
        --ualif-button-bg: {THEME["button_bg"]};
        --ualif-button-text: {THEME["button_text"]};
        --ualif-alert-bg: {THEME["alert_bg"]};
        --ualif-code-bg: {THEME["code_bg"]};
    }}

    /* =====================================================
       FIX 1: REMOVE WHITE TOP HEADER / TOOLBAR BAR
       ===================================================== */

    html,
    body,
    [data-testid="stApp"],
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {{
        background-color: var(--ualif-bg) !important;
        color: var(--ualif-text) !important;
    }}

    /* Streamlit top header */

    header[data-testid="stHeader"] {{
        background: var(--ualif-bg) !important;
        background-color: var(--ualif-bg) !important;
        border-bottom: none !important;
        box-shadow: none !important;
    }}

    header[data-testid="stHeader"] * {{
        color: var(--ualif-text) !important;
    }}

    /* Header toolbar */

    [data-testid="stToolbar"] {{
        background: transparent !important;
        color: var(--ualif-text) !important;
    }}

    [data-testid="stDecoration"] {{
        background: var(--ualif-bg) !important;
        display: none !important;
    }}

    [data-testid="stStatusWidget"] {{
        background: var(--ualif-card) !important;
        color: var(--ualif-text) !important;
    }}

    /* Top-right menu and toolbar buttons */

    header[data-testid="stHeader"] button {{
        color: var(--ualif-text) !important;
    }}

    header[data-testid="stHeader"] svg {{
        fill: var(--ualif-text) !important;
        color: var(--ualif-text) !important;
    }}

    /* Main application */

    .stApp {{
        background-color: var(--ualif-bg) !important;
        color: var(--ualif-text) !important;
    }}

    [data-testid="stAppViewContainer"] {{
        background-color: var(--ualif-bg) !important;
    }}

    [data-testid="stMain"] {{
        background-color: var(--ualif-bg) !important;
    }}

    /* Main content spacing */

    .main .block-container {{
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
        max-width: 1500px;
    }}

    /* =====================================================
       SIDEBAR
       ===================================================== */

    section[data-testid="stSidebar"] {{
        background-color: var(--ualif-sidebar) !important;
        border-right: 1px solid var(--ualif-border-soft) !important;
    }}

    section[data-testid="stSidebar"] > div {{
        background-color: var(--ualif-sidebar) !important;
    }}

    section[data-testid="stSidebar"] * {{
        color: var(--ualif-text);
    }}

    /* =====================================================
       HEADINGS AND TEXT
       ===================================================== */

    h1, h2, h3, h4, h5, h6 {{
        color: var(--ualif-heading) !important;
    }}

    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {{
        color: var(--ualif-text);
    }}

    [data-testid="stCaptionContainer"] p {{
        color: var(--ualif-subtle) !important;
    }}

    /* =====================================================
       DIVIDERS
       ===================================================== */

    hr {{
        border: none !important;
        border-top: 1px solid var(--ualif-border-soft) !important;
        margin-top: 1.5rem !important;
        margin-bottom: 1.5rem !important;
    }}

    /* =====================================================
       METRIC CARDS
       ===================================================== */

    div[data-testid="stMetric"] {{
        background-color: var(--ualif-card) !important;
        border: 1px solid var(--ualif-border) !important;
        border-radius: 12px !important;
        padding: 18px 20px !important;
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

    /* =====================================================
       INPUTS
       ===================================================== */

    div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"] > div {{
        background-color: var(--ualif-input) !important;
        border: 1px solid var(--ualif-border) !important;
        border-radius: 8px !important;
        box-shadow: none !important;
    }}

    div[data-baseweb="input"] input,
    div[data-baseweb="textarea"] textarea {{
        color: var(--ualif-text) !important;
        -webkit-text-fill-color: var(--ualif-text) !important;
        background-color: transparent !important;
    }}

    div[data-baseweb="input"] input::placeholder,
    div[data-baseweb="textarea"] textarea::placeholder {{
        color: var(--ualif-subtle) !important;
        -webkit-text-fill-color: var(--ualif-subtle) !important;
        opacity: 1 !important;
    }}

    /* =====================================================
       SELECT BOXES
       ===================================================== */

    div[data-baseweb="select"] > div {{
        background-color: var(--ualif-input) !important;
        border: 1px solid var(--ualif-border) !important;
        border-radius: 8px !important;
        box-shadow: none !important;
    }}

    div[data-baseweb="select"] span,
    div[data-baseweb="select"] input {{
        color: var(--ualif-text) !important;
        -webkit-text-fill-color: var(--ualif-text) !important;
    }}

    div[data-baseweb="popover"] {{
        background-color: var(--ualif-card) !important;
        border: 1px solid var(--ualif-border) !important;
    }}

    div[data-baseweb="menu"] {{
        background-color: var(--ualif-card) !important;
    }}

    div[data-baseweb="menu"] li {{
        color: var(--ualif-text) !important;
    }}

    /* =====================================================
       MULTISELECT TAGS
       ===================================================== */

    span[data-baseweb="tag"] {{
        background-color: var(--ualif-hover) !important;
        border: 1px solid var(--ualif-border) !important;
        color: var(--ualif-text) !important;
    }}

    span[data-baseweb="tag"] span {{
        color: var(--ualif-text) !important;
    }}

    /* =====================================================
       BUTTONS
       ===================================================== */

    .stButton > button,
    .stDownloadButton > button {{
        background-color: var(--ualif-button-bg) !important;
        color: var(--ualif-button-text) !important;
        border: 1px solid var(--ualif-border) !important;
        border-radius: 9px !important;
        box-shadow: none !important;
        font-weight: 600;
        transition: background-color 0.2s ease;
    }}

    .stButton > button:hover,
    .stDownloadButton > button:hover {{
        border-color: var(--ualif-subtle) !important;
        background-color: var(--ualif-hover) !important;
        color: var(--ualif-heading) !important;
    }}

    /* =====================================================
       EXPANDERS
       ===================================================== */

    div[data-testid="stExpander"] {{
        background-color: var(--ualif-card) !important;
        border: 1px solid var(--ualif-border) !important;
        border-radius: 10px !important;
        overflow: hidden;
    }}

    div[data-testid="stExpander"] summary {{
        color: var(--ualif-heading) !important;
        background-color: var(--ualif-card) !important;
    }}

    div[data-testid="stExpander"] summary:hover {{
        background-color: var(--ualif-hover) !important;
    }}

    div[data-testid="stExpander"] details {{
        border: none !important;
    }}

    /* =====================================================
       ALERTS
       ===================================================== */

    div[data-testid="stAlert"] {{
        border-radius: 10px !important;
        border: 1px solid var(--ualif-border) !important;
    }}

    /* =====================================================
       DATAFRAMES
       ===================================================== */

    div[data-testid="stDataFrame"] {{
        border: 1px solid var(--ualif-border) !important;
        border-radius: 9px !important;
        overflow: hidden;
    }}

    /* =====================================================
       RADIO BUTTONS AND CHECKBOXES
       ===================================================== */

    div[data-testid="stRadio"] label,
    div[data-testid="stCheckbox"] label {{
        color: var(--ualif-text) !important;
    }}

    /* =====================================================
       PLOTLY CONTAINERS
       ===================================================== */

    div[data-testid="stPlotlyChart"] {{
        border: 1px solid var(--ualif-border-soft) !important;
        border-radius: 10px !important;
        padding: 8px !important;
        background-color: var(--ualif-card) !important;
        overflow: hidden;
    }}

    /* =====================================================
       FOOTER
       ===================================================== */

    .ualif-footer {{
        background-color: var(--ualif-card);
        border: 1px solid var(--ualif-border);
        border-radius: 12px;
        padding: 22px;
        margin-top: 20px;
        text-align: center;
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
# 4. PLOTLY THEME HELPER
# ============================================================

def apply_chart_theme(fig, height=450):

    fig.update_layout(
        template=THEME["plot_template"],
        paper_bgcolor=THEME["card"],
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
            bgcolor="rgba(0,0,0,0)"
        ),
        hoverlabel=dict(
            bgcolor=THEME["input"],
            bordercolor=THEME["border"],
            font=dict(color=THEME["text"])
        ),
        xaxis=dict(
            title_font=dict(color=THEME["muted"]),
            tickfont=dict(color=THEME["text"]),
            gridcolor=THEME["grid"],
            linecolor=THEME["border"],
            zerolinecolor=THEME["grid"]
        ),
        yaxis=dict(
            title_font=dict(color=THEME["muted"]),
            tickfont=dict(color=THEME["text"]),
            gridcolor=THEME["grid"],
            linecolor=THEME["border"],
            zerolinecolor=THEME["grid"]
        ),
        margin=dict(l=40, r=30, t=65, b=50),
        height=height
    )

    return fig


# ============================================================
# 5. HEADER
# ============================================================

st.title("🎯 Recommendation Analytics")

st.caption(
    "Explore UALIF's rule-based recommendation engine, "
    "learner support priorities and evidence-based suggestions."
)


# ============================================================
# 6. LOAD DATA
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

DETAILS_FILE = PROCESSED_PATH / "ualif_recommendation_details.csv"
SUMMARY_FILE = PROCESSED_PATH / "ualif_recommendation_summary.csv"


@st.cache_data
def load_data():

    details = pd.read_csv(DETAILS_FILE)

    summary = None

    if SUMMARY_FILE.exists():
        summary = pd.read_csv(SUMMARY_FILE)

    return details, summary


if not DETAILS_FILE.exists():

    st.error(
        f"Required recommendation data file not found: {DETAILS_FILE}"
    )

    st.stop()


try:

    details_df, summary_df = load_data()

except Exception as error:

    st.error(f"Unable to load recommendation data: {error}")

    st.stop()


# ============================================================
# 7. DATA VALIDATION
# ============================================================

required_columns = [
    "unified_learner_id",
    "index",
    "category",
    "priority",
    "recommendation"
]

missing_columns = [
    col for col in required_columns
    if col not in details_df.columns
]

if missing_columns:

    st.error(f"Missing required columns: {missing_columns}")

    st.stop()


# ============================================================
# 8. SIDEBAR FILTERS
# ============================================================

st.sidebar.markdown("---")
st.sidebar.header("Recommendation Filters")

filtered_df = details_df.copy()

if "code_module" in filtered_df.columns:

    modules = sorted(
        filtered_df["code_module"].dropna().astype(str).unique()
    )

    selected_modules = st.sidebar.multiselect(
        "Select Course Modules",
        modules,
        default=modules
    )

    filtered_df = filtered_df[
        filtered_df["code_module"].astype(str).isin(selected_modules)
    ]


if "code_presentation" in filtered_df.columns:

    presentations = sorted(
        filtered_df["code_presentation"].dropna().astype(str).unique()
    )

    selected_presentations = st.sidebar.multiselect(
        "Select Presentations",
        presentations,
        default=presentations
    )

    filtered_df = filtered_df[
        filtered_df["code_presentation"]
        .astype(str).isin(selected_presentations)
    ]


priorities = sorted(
    filtered_df["priority"].dropna().astype(str).unique()
)

selected_priorities = st.sidebar.multiselect(
    "Recommendation Priority",
    priorities,
    default=priorities
)

filtered_df = filtered_df[
    filtered_df["priority"].astype(str).isin(selected_priorities)
]


categories = sorted(
    filtered_df["category"].dropna().astype(str).unique()
)

selected_categories = st.sidebar.multiselect(
    "Recommendation Category",
    categories,
    default=categories
)

filtered_df = filtered_df[
    filtered_df["category"].astype(str).isin(selected_categories)
]


# ============================================================
# 9. KPI OVERVIEW
# ============================================================

st.subheader("Recommendation Overview")

total_records = len(filtered_df)

unique_learners = filtered_df["unified_learner_id"].nunique()

high_priority = (
    filtered_df["priority"].astype(str).str.upper() == "HIGH"
).sum()

insufficient_evidence = (
    filtered_df["category"].astype(str).str.upper()
    == "INSUFFICIENT_EVIDENCE"
).sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Recommendation Records", f"{total_records:,}")
col2.metric("Learner Contexts", f"{unique_learners:,}")
col3.metric("High Priority Records", f"{high_priority:,}")
col4.metric("Insufficient Evidence", f"{insufficient_evidence:,}")


st.divider()


# ============================================================
# 10. PRIORITY ANALYSIS
# ============================================================

st.subheader("1. Recommendation Priority Distribution")

priority_counts = (
    filtered_df["priority"]
    .astype(str)
    .value_counts()
    .reset_index()
)

priority_counts.columns = ["Priority", "Count"]

if not priority_counts.empty:

    fig_priority = px.bar(
        priority_counts,
        x="Priority",
        y="Count",
        text="Count",
        title="Distribution of Recommendation Priorities"
    )

    fig_priority.update_traces(
        textposition="outside"
    )

    fig_priority.update_layout(
        xaxis_title="Priority Level",
        yaxis_title="Number of Recommendations"
    )

    fig_priority = apply_chart_theme(fig_priority, 450)

    st.plotly_chart(fig_priority, width="stretch")

else:

    st.info("No recommendation records match the selected filters.")


# ============================================================
# 11. CATEGORY ANALYSIS
# ============================================================

st.subheader("2. Recommendation Categories")

category_counts = (
    filtered_df["category"]
    .astype(str)
    .value_counts()
    .reset_index()
)

category_counts.columns = ["Category", "Count"]

if not category_counts.empty:

    fig_category = px.bar(
        category_counts,
        x="Count",
        y="Category",
        orientation="h",
        text="Count",
        title="Learner Support and Development Categories"
    )

    fig_category.update_traces(
        textposition="outside"
    )

    fig_category.update_layout(
        yaxis_title="Recommendation Category",
        xaxis_title="Number of Recommendations"
    )

    fig_category = apply_chart_theme(fig_category, 550)

    st.plotly_chart(fig_category, width="stretch")

else:

    st.info("No category data available for the selected filters.")


# ============================================================
# 12. INDEX-WISE RECOMMENDATION ANALYSIS
# ============================================================

st.subheader("3. Index-wise Recommendation Analysis")

index_counts = (
    filtered_df["index"]
    .astype(str)
    .value_counts()
    .reset_index()
)

index_counts.columns = ["Learning Index", "Count"]

if not index_counts.empty:

    fig_index = px.pie(
        index_counts,
        names="Learning Index",
        values="Count",
        hole=0.45,
        title="Recommendations Across UALIF Learning Indices"
    )

    fig_index.update_layout(
        legend=dict(font=dict(color=THEME["text"]))
    )

    fig_index = apply_chart_theme(fig_index, 450)

    st.plotly_chart(fig_index, width="stretch")

else:

    st.info("No index data available for the selected filters.")


# ============================================================
# 13. COURSE-WISE ANALYSIS
# ============================================================

if "code_module" in filtered_df.columns:

    st.subheader("4. Course-wise Recommendation Patterns")

    course_counts = (
        filtered_df.groupby("code_module")
        .size()
        .reset_index(name="Recommendation Count")
    )

    if not course_counts.empty:

        fig_course = px.bar(
            course_counts,
            x="code_module",
            y="Recommendation Count",
            text="Recommendation Count",
            title="Recommendations Across Course Modules"
        )

        fig_course.update_traces(
            textposition="outside"
        )

        fig_course.update_layout(
            xaxis_title="Course Module",
            yaxis_title="Recommendation Count"
        )

        fig_course = apply_chart_theme(fig_course, 450)

        st.plotly_chart(fig_course, width="stretch")

    else:

        st.info("No course-wise recommendation data available.")


# ============================================================
# 14. LEARNER SEARCH
# ============================================================

st.divider()

st.subheader("5. Individual Learner Recommendations")

learner_id = st.text_input(
    "Enter Unified Learner ID",
    placeholder="Example: 11391_AAA_2013J"
)

if learner_id.strip():

    learner_data = filtered_df[
        filtered_df["unified_learner_id"]
        .astype(str)
        .str.contains(
            learner_id,
            case=False,
            na=False,
            regex=False
        )
    ]

    if learner_data.empty:

        st.warning(
            "No recommendation records found for this learner "
            "under the selected filters."
        )

    else:

        st.success(
            f"Found {len(learner_data)} recommendation records."
        )

        for _, row in learner_data.iterrows():

            index_name = row.get("index", "Not available")
            category = row.get("category", "Not available")
            priority = row.get("priority", "Not available")

            recommendation = row.get(
                "recommendation",
                "No recommendation available."
            )

            with st.expander(
                f"{index_name} | {category} | Priority: {priority}"
            ):

                st.markdown("**Recommendation**")
                st.write(recommendation)

                if "evidence_based_rationale" in learner_data.columns:

                    st.markdown("**Evidence-based Rationale**")

                    rationale = row.get("evidence_based_rationale")

                    if pd.notna(rationale):
                        st.write(rationale)
                    else:
                        st.caption("No rationale information available.")

                if "interpretation_limitation" in learner_data.columns:

                    st.markdown("**Interpretation Limitation**")

                    limitation = row.get("interpretation_limitation")

                    if pd.notna(limitation):
                        st.info(limitation)
                    else:
                        st.caption("No limitation information available.")

                if "code_module" in learner_data.columns:

                    st.caption(
                        f"Course: {row.get('code_module')} | "
                        f"Presentation: {row.get('code_presentation', 'N/A')}"
                    )


# ============================================================
# 15. RECOMMENDATION DATA TABLE
# ============================================================

st.divider()

st.subheader("6. Recommendation Records")

display_columns = [
    col for col in [
        "unified_learner_id",
        "code_module",
        "code_presentation",
        "index",
        "category",
        "priority",
        "recommendation"
    ]
    if col in filtered_df.columns
]

if not filtered_df.empty:

    st.dataframe(
        filtered_df[display_columns],
        width="stretch",
        hide_index=True
    )

else:

    st.info(
        "No recommendation records are available "
        "for the selected filters."
    )


# ============================================================
# 16. DOWNLOAD REPORT
# ============================================================

st.subheader("7. Export Recommendation Analysis")

csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Recommendation Analysis CSV",
    data=csv_data,
    file_name="UALIF_Recommendation_Analytics.csv",
    mime="text/csv",
    width="stretch"
)


# ============================================================
# 17. RESEARCH INTERPRETATION
# ============================================================

st.divider()

st.subheader("Research Interpretation")

st.markdown("""
The UALIF Recommendation Engine translates multidimensional learner
analytics into structured learning suggestions.

Recommendations are generated using predefined rules based on the
Learning Performance Index (LPI), Learning Progression Index (LPrI),
Learning Engagement Index (LEI), and Learning Consistency Index (LCI).

The recommendation layer supports:

- Identification of learner development areas.
- Differentiation between performance, progression, engagement
  and consistency-related support.
- Identification of insufficient evidence before generating
  index-specific suggestions.
- Generation of interpretable, learner-context-specific
  recommendations.

**Important limitation:** These are rule-based decision-support
recommendations. Their effectiveness has not yet been established
through a controlled intervention study. Recommendation priorities
are exploratory rules, not validated academic risk classifications.
""")


# ============================================================
# 18. FOOTER
# ============================================================

st.markdown(
    """
    <div class="ualif-footer">
        <h3>🎓 UALIF</h3>
        <p>Unified Adaptive Learning Intelligence Framework</p>
        <p>Learning Performance Analysis in Digital Education</p>
        <p style="font-size: 12px;">
            Recommendation Analytics | Research Prototype | OULAD Dataset
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
