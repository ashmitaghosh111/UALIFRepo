
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "dataset" / "processed"

INTELLIGENCE_FILE = DATA_PATH / "unified_learner_intelligence.csv"
XAI_FILE = DATA_PATH / "ualif_xai_explanations.csv"
RECOMMENDATION_FILE = DATA_PATH / "ualif_recommendation_details.csv"


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="UALIF | Learning Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 3. THEME CONFIGURATION
# ============================================================

theme_choice = st.sidebar.radio(
    "Dashboard Appearance",
    ["Dark", "Light"],
    horizontal=True,
    key="ualif_theme"
)

if theme_choice == "Dark":

    THEME = {
        "app_bg": "#0B1120",
        "sidebar_bg": "#111827",
        "card_bg": "#1E293B",
        "input_bg": "#1E293B",
        "border": "#334155",
        "text": "#E2E8F0",
        "heading": "#F8FAFC",
        "muted": "#CBD5E1",
        "subtle": "#94A3B8",
        "metric_value": "#FFFFFF",
        "alert_bg": "#1E293B",
        "hover_bg": "#334155",
        "table_header": "#334155",
        "plotly_template": "plotly_dark"
    }

else:

    THEME = {
        "app_bg": "#F1F5F9",
        "sidebar_bg": "#FFFFFF",
        "card_bg": "#FFFFFF",
        "input_bg": "#FFFFFF",
        "border": "#CBD5E1",
        "text": "#1E293B",
        "heading": "#0F172A",
        "muted": "#475569",
        "subtle": "#64748B",
        "metric_value": "#0F172A",
        "alert_bg": "#E2EAF4",
        "hover_bg": "#E2E8F0",
        "table_header": "#E2E8F0",
        "plotly_template": "plotly_white"
    }


# ============================================================
# 4. GLOBAL DYNAMIC CSS
# ============================================================

st.markdown(f"""
<style>

/* ==========================================================
   GLOBAL APPLICATION
   ========================================================== */

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {{
    background-color: {THEME["app_bg"]} !important;
    color: {THEME["text"]} !important;
}}

html,
body {{
    background-color: {THEME["app_bg"]} !important;
    color: {THEME["text"]} !important;
}}

[data-testid="stVerticalBlock"] {{
    color: {THEME["text"]};
}}


/* ==========================================================
   SIDEBAR
   ========================================================== */

section[data-testid="stSidebar"] {{
    background-color: {THEME["sidebar_bg"]} !important;
    border-right: 1px solid {THEME["border"]};
}}

section[data-testid="stSidebar"] > div {{
    background-color: {THEME["sidebar_bg"]} !important;
}}

section[data-testid="stSidebar"] * {{
    color: {THEME["text"]};
}}


/* ==========================================================
   HEADINGS AND TEXT
   ========================================================== */

h1, h2, h3, h4, h5, h6 {{
    color: {THEME["heading"]} !important;
}}

p, li, label {{
    color: {THEME["text"]};
}}

.stMarkdown {{
    color: {THEME["text"]} !important;
}}

[data-testid="stCaptionContainer"] {{
    color: {THEME["subtle"]} !important;
}}

.subtitle {{
    color: {THEME["subtle"]} !important;
    font-size: 15px;
    line-height: 1.7;
}}


/* ==========================================================
   METRIC CARDS
   ========================================================== */

div[data-testid="stMetric"] {{
    background-color: {THEME["card_bg"]} !important;
    border: 1px solid {THEME["border"]} !important;
    padding: 20px 18px;
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.10);
}}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p {{
    color: {THEME["muted"]} !important;
    font-size: 14px !important;
}}

div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] * {{
    color: {THEME["metric_value"]} !important;
    font-size: 30px !important;
    font-weight: 700 !important;
}}

div[data-testid="stMetricDelta"] {{
    color: {THEME["subtle"]} !important;
    font-size: 12px !important;
}}


/* ==========================================================
   INPUTS
   ========================================================== */

.stTextInput input,
.stTextArea textarea,
.stNumberInput input,
.stDateInput input {{
    background-color: {THEME["input_bg"]} !important;
    color: {THEME["text"]} !important;
    border: 1px solid {THEME["border"]} !important;
}}

div[data-baseweb="select"] > div {{
    background-color: {THEME["input_bg"]} !important;
    border-color: {THEME["border"]} !important;
    color: {THEME["text"]} !important;
}}

div[data-baseweb="select"] * {{
    color: {THEME["text"]} !important;
}}

div[data-baseweb="popover"],
div[data-baseweb="menu"] {{
    background-color: {THEME["card_bg"]} !important;
}}

div[role="option"] {{
    background-color: {THEME["card_bg"]} !important;
    color: {THEME["text"]} !important;
}}

div[role="option"]:hover {{
    background-color: {THEME["hover_bg"]} !important;
}}


/* ==========================================================
   RADIO BUTTONS AND CHECKBOXES
   ========================================================== */

div[data-testid="stRadio"],
div[data-testid="stCheckbox"] {{
    color: {THEME["text"]} !important;
}}

div[data-testid="stRadio"] label,
div[data-testid="stCheckbox"] label {{
    color: {THEME["text"]} !important;
}}


/* ==========================================================
   EXPANDERS
   ========================================================== */

details {{
    background-color: {THEME["card_bg"]} !important;
    border: 1px solid {THEME["border"]} !important;
    border-radius: 10px !important;
}}

details summary {{
    color: {THEME["heading"]} !important;
}}

details > div {{
    background-color: {THEME["card_bg"]} !important;
}}


/* ==========================================================
   DATAFRAMES AND TABLES
   ========================================================== */

[data-testid="stDataFrame"],
[data-testid="stTable"] {{
    background-color: {THEME["card_bg"]} !important;
    border: 1px solid {THEME["border"]} !important;
    border-radius: 10px;
    overflow: hidden;
}}


/* ==========================================================
   ALERTS
   ========================================================== */

div[data-testid="stAlert"] {{
    background-color: {THEME["alert_bg"]} !important;
    border: 1px solid {THEME["border"]} !important;
    border-radius: 10px;
}}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span {{
    color: {THEME["text"]} !important;
}}


/* ==========================================================
   BUTTONS
   ========================================================== */

.stButton button {{
    background-color: {THEME["card_bg"]} !important;
    color: {THEME["text"]} !important;
    border: 1px solid {THEME["border"]} !important;
    border-radius: 8px;
}}

.stButton button:hover {{
    background-color: {THEME["hover_bg"]} !important;
    border-color: {THEME["subtle"]} !important;
}}


/* ==========================================================
   DIVIDERS
   ========================================================== */

hr {{
    border-color: {THEME["border"]} !important;
    margin-top: 25px;
    margin-bottom: 25px;
}}


/* ==========================================================
   STREAMLIT HEADER
   ========================================================== */

header[data-testid="stHeader"],
div[data-testid="stToolbar"],
div[data-testid="stDecoration"],
.stAppHeader {{
    background-color: {THEME["app_bg"]} !important;
}}

header[data-testid="stHeader"] button {{
    color: {THEME["text"]} !important;
}}


/* ==========================================================
   PLOTLY CHART CONTAINERS
   ========================================================== */

div[data-testid="stPlotlyChart"] {{
    background-color: {THEME["app_bg"]} !important;
    border-radius: 10px;
}}


/* ==========================================================
   FOOTER
   ========================================================== */

footer {{
    visibility: hidden;
}}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 5. COMMON PLOTLY THEME FUNCTION
# ============================================================

def apply_chart_theme(fig, height=420):

    fig.update_layout(
        template=THEME["plotly_template"],
        paper_bgcolor=THEME["app_bg"],
        plot_bgcolor=THEME["card_bg"],
        font=dict(
            color=THEME["text"],
            family="Arial",
            size=13
        ),
        title_font=dict(
            color=THEME["heading"],
            size=18
        ),
        legend=dict(
            font=dict(color=THEME["text"])
        ),
        height=height,
        margin=dict(l=35, r=25, t=65, b=40)
    )

    fig.update_xaxes(
        gridcolor=THEME["border"],
        zerolinecolor=THEME["border"]
    )

    fig.update_yaxes(
        gridcolor=THEME["border"],
        zerolinecolor=THEME["border"]
    )

    return fig


# ============================================================
# 6. LOAD DATASETS
# ============================================================

@st.cache_data
def load_csv(file_path):

    if not file_path.exists():
        return None

    try:
        return pd.read_csv(file_path)

    except Exception as error:
        return str(error)


intelligence = load_csv(INTELLIGENCE_FILE)
xai_data = load_csv(XAI_FILE)
recommendation_data = load_csv(RECOMMENDATION_FILE)


# ============================================================
# 7. DATA VALIDATION
# ============================================================

if intelligence is None:

    st.error("Unified learner intelligence dataset was not found.")
    st.code(str(INTELLIGENCE_FILE))
    st.stop()

if isinstance(intelligence, str):

    st.error(f"Error loading intelligence dataset: {intelligence}")
    st.stop()


required_columns = [
    "unified_learner_id",
    "LPI_score",
    "LPrI_score",
    "LEI_score",
    "LCI_score"
]

missing_columns = [
    col for col in required_columns
    if col not in intelligence.columns
]

if missing_columns:

    st.error(f"Missing required columns: {missing_columns}")
    st.stop()


# ============================================================
# 8. INDEX CONFIGURATION
# ============================================================

index_columns = {
    "LPI": "LPI_score",
    "LPrI": "LPrI_score",
    "LEI": "LEI_score",
    "LCI": "LCI_score"
}

index_descriptions = {
    "LPI": "Learning Performance Index",
    "LPrI": "Learning Progression Index",
    "LEI": "Learning Engagement Index",
    "LCI": "Learning Consistency Index"
}

total_learners = len(intelligence)

index_availability = {
    name: intelligence[column].notna().sum()
    for name, column in index_columns.items()
}

all_four_available = intelligence[
    list(index_columns.values())
].notna().all(axis=1).sum()


# ============================================================
# 9. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown(f"""
<h2 style="color:{THEME["heading"]};">
🎓 UALIF Navigation
</h2>

<p style="color:{THEME["subtle"]};font-size:13px;">
Unified Adaptive Learning Intelligence Framework
</p>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

dashboard_page = st.sidebar.radio(
    "Select Dashboard",
    ["Intelligence Overview"]
)

st.sidebar.markdown("---")

st.sidebar.markdown("""
### Analytical Dimensions

**LPI** – Learning Performance Index

**LPrI** – Learning Progression Index

**LEI** – Learning Engagement Index

**LCI** – Learning Consistency Index
""")

st.sidebar.markdown("---")

st.sidebar.caption(
    "UALIF Research Prototype | OULAD Dataset"
)


# ============================================================
# 10. DASHBOARD HEADER
# ============================================================

st.markdown(f"""
<h1 style="color:{THEME["heading"]};">
🎓 UALIF Learning Intelligence Dashboard
</h1>

<p class="subtitle">
A multidimensional analytical framework for understanding
learning performance, progression, engagement and consistency.
</p>
""", unsafe_allow_html=True)

st.markdown("---")


# ============================================================
# 11. LEARNER OVERVIEW
# ============================================================

st.subheader("📊 Learner Intelligence Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Total Learner Contexts",
        f"{total_learners:,}"
    )

with col2:

    percentage = (
        all_four_available / total_learners * 100
        if total_learners > 0 else 0
    )

    st.metric(
        "All Four Indices Available",
        f"{all_four_available:,}",
        delta=f"{percentage:.2f}%"
    )

with col3:

    engagement_count = index_availability["LEI"]

    engagement_percentage = (
        engagement_count / total_learners * 100
        if total_learners > 0 else 0
    )

    st.metric(
        "Engagement Evidence Available",
        f"{engagement_count:,}",
        delta=f"{engagement_percentage:.2f}%"
    )

with col4:

    performance_count = index_availability["LPI"]

    performance_percentage = (
        performance_count / total_learners * 100
        if total_learners > 0 else 0
    )

    st.metric(
        "Performance Evidence Available",
        f"{performance_count:,}",
        delta=f"{performance_percentage:.2f}%"
    )


# ============================================================
# 12. FOUR ANALYTICAL INDEX CARDS
# ============================================================

st.markdown("---")

st.subheader("🧠 Learning Intelligence Dimensions")

index_cards = st.columns(4)

for (index_name, column), card in zip(
    index_columns.items(),
    index_cards
):

    scores = intelligence[column].dropna()

    with card:

        if not scores.empty:

            st.metric(
                label=index_name,
                value=f"{scores.mean():.2f}",
                delta=f"{len(scores):,} records available"
            )

        else:

            st.metric(
                label=index_name,
                value="N/A"
            )

        st.caption(index_descriptions[index_name])


# ============================================================
# 13. EVIDENCE COVERAGE ANALYSIS
# ============================================================

st.markdown("---")

st.subheader("📌 Analytical Evidence Coverage")

coverage_data = pd.DataFrame({
    "Index": list(index_availability.keys()),
    "Available": list(index_availability.values())
})

coverage_data["Unavailable"] = (
    total_learners - coverage_data["Available"]
)

coverage_long = coverage_data.melt(
    id_vars="Index",
    value_vars=["Available", "Unavailable"],
    var_name="Evidence Status",
    value_name="Learner Contexts"
)

fig_coverage = px.bar(
    coverage_long,
    x="Index",
    y="Learner Contexts",
    color="Evidence Status",
    barmode="stack",
    text_auto=True,
    title="Evidence Availability Across Analytical Indices",
    color_discrete_map={
        "Available": "#22C55E",
        "Unavailable": "#64748B"
    }
)

fig_coverage = apply_chart_theme(fig_coverage)

st.plotly_chart(
    fig_coverage,
    width="stretch"
)


# ============================================================
# 14. INDEX SCORE DISTRIBUTION
# ============================================================

st.markdown("---")

st.subheader("📈 Analytical Index Distribution")

selected_index = st.selectbox(
    "Select an analytical index",
    list(index_columns.keys())
)

selected_column = index_columns[selected_index]

index_scores = intelligence[selected_column].dropna()

if not index_scores.empty:

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        fig_histogram = px.histogram(
            x=index_scores,
            nbins=30,
            title=f"{selected_index} Score Distribution",
            labels={
                "x": "Index Score",
                "count": "Learner Contexts"
            },
            color_discrete_sequence=["#38BDF8"]
        )

        fig_histogram = apply_chart_theme(
            fig_histogram,
            height=400
        )

        st.plotly_chart(
            fig_histogram,
            width="stretch"
        )

    with chart_col2:

        fig_box = px.box(
            y=index_scores,
            title=f"{selected_index} Statistical Distribution",
            labels={
                "y": "Index Score"
            },
            color_discrete_sequence=["#A78BFA"]
        )

        fig_box = apply_chart_theme(
            fig_box,
            height=400
        )

        st.plotly_chart(
            fig_box,
            width="stretch"
        )

else:

    st.warning(
        "No scores available for the selected index."
    )


# ============================================================
# 15. STATISTICAL SUMMARY
# ============================================================

st.markdown("---")

st.subheader("📋 Statistical Summary")

summary_records = []

for index_name, column in index_columns.items():

    scores = intelligence[column].dropna()

    if not scores.empty:

        summary_records.append({

            "Index": index_name,

            "Available Records": len(scores),

            "Mean": round(scores.mean(), 2),

            "Median": round(scores.median(), 2),

            "Standard Deviation": round(scores.std(), 2),

            "Minimum": round(scores.min(), 2),

            "Maximum": round(scores.max(), 2)

        })

summary_df = pd.DataFrame(summary_records)

if not summary_df.empty:

    st.dataframe(
        summary_df,
        width="stretch",
        hide_index=True
    )

else:

    st.warning("No statistical records available.")


# ============================================================
# 16. MULTIDIMENSIONAL EVIDENCE AVAILABILITY
# ============================================================

st.markdown("---")

st.subheader("🔍 Multidimensional Evidence Availability")

availability_columns = list(index_columns.values())

availability_groups = (
    intelligence[availability_columns]
    .notna()
    .sum(axis=1)
    .map({
        0: "No indices available",
        1: "One index available",
        2: "Two indices available",
        3: "Three indices available",
        4: "All four indices available"
    })
)

availability_summary = (
    availability_groups
    .value_counts()
    .reindex([
        "No indices available",
        "One index available",
        "Two indices available",
        "Three indices available",
        "All four indices available"
    ], fill_value=0)
    .rename_axis("Evidence Combination")
    .reset_index(name="Learner Contexts")
)

fig_availability = px.pie(
    availability_summary[
        availability_summary["Learner Contexts"] > 0
    ],
    names="Evidence Combination",
    values="Learner Contexts",
    hole=0.48,
    title="Distribution of Learner Evidence Coverage",
    color_discrete_sequence=[
        "#64748B",
        "#38BDF8",
        "#A78BFA",
        "#F59E0B",
        "#22C55E"
    ]
)

fig_availability = apply_chart_theme(
    fig_availability,
    height=450
)

st.plotly_chart(
    fig_availability,
    width="stretch"
)


# ============================================================
# 17. RECOMMENDATION ENGINE
# ============================================================

st.markdown("---")

st.subheader("💡 Recommendation Engine Overview")

if recommendation_data is not None and not isinstance(
    recommendation_data, str
):

    st.caption(
        "Distribution of recommendations generated by the "
        "rule-based UALIF recommendation engine."
    )

    priority_column = next(
        (
            col for col in recommendation_data.columns
            if col.lower() == "priority"
        ),
        None
    )

    category_column = next(
        (
            col for col in recommendation_data.columns
            if col.lower() == "category"
        ),
        None
    )

    if priority_column:

        priority_summary = (
            recommendation_data[priority_column]
            .fillna("NOT ASSIGNED")
            .astype(str)
            .str.upper()
            .value_counts()
            .reset_index()
        )

        priority_summary.columns = [
            "Priority",
            "Recommendation Count"
        ]

        fig_priority = px.bar(
            priority_summary,
            x="Priority",
            y="Recommendation Count",
            text="Recommendation Count",
            color="Priority",
            title="Recommendation Priority Distribution",
            color_discrete_map={
                "HIGH": "#EF4444",
                "MEDIUM": "#F59E0B",
                "LOW": "#22C55E",
                "NOT ASSIGNED": "#64748B"
            }
        )

        fig_priority = apply_chart_theme(
            fig_priority,
            height=400
        )

        fig_priority.update_layout(
            showlegend=False
        )

        st.plotly_chart(
            fig_priority,
            width="stretch"
        )

    if category_column:

        st.markdown("#### Recommendation Categories")

        category_summary = (
            recommendation_data[category_column]
            .fillna("UNCLASSIFIED")
            .astype(str)
            .value_counts()
            .reset_index()
        )

        category_summary.columns = [
            "Recommendation Category",
            "Count"
        ]

        st.dataframe(
            category_summary,
            width="stretch",
            hide_index=True
        )

    if not priority_column and not category_column:

        st.warning(
            "No priority or category columns were found "
            "in the recommendation dataset."
        )

else:

    st.warning(
        "Recommendation dataset is unavailable."
    )


# ============================================================
# 18. EXPLAINABLE AI MODULE
# ============================================================

st.markdown("---")

st.subheader("🔎 Explainable AI Module")

if xai_data is not None and not isinstance(xai_data, str):

    xai_col1, xai_col2 = st.columns(2)

    with xai_col1:

        st.metric(
            "XAI Explanation Records",
            f"{len(xai_data):,}"
        )

    with xai_col2:

        if "unified_learner_id" in xai_data.columns:

            unique_learners = (
                xai_data["unified_learner_id"].nunique()
            )

            st.metric(
                "Learner Contexts with Explanations",
                f"{unique_learners:,}"
            )

        else:

            st.metric(
                "Unique Learner Contexts",
                "N/A"
            )

    st.success(
        "The UALIF Explainable AI module output "
        "has been loaded successfully."
    )

    st.caption(
        "The current implementation uses transparent, "
        "rule-based explanations of index components. "
        "It is not a SHAP-based or predictive model explanation."
    )

else:

    st.warning(
        "XAI explanation dataset is unavailable."
    )


# ============================================================
# 19. DATASET INFORMATION
# ============================================================

st.markdown("---")

with st.expander("📂 View Dataset Information"):

    st.markdown(
        "### Unified Learner Intelligence Dataset"
    )

    st.write(
        f"Number of learner contexts: {len(intelligence):,}"
    )

    st.write(
        f"Number of attributes: {len(intelligence.columns)}"
    )

    duplicates = intelligence[
        "unified_learner_id"
    ].duplicated().sum()

    st.write(
        f"Duplicate learner-context identifiers: {duplicates}"
    )

    st.markdown("### Available Attributes")

    st.write(list(intelligence.columns))

    st.markdown("### Sample Records")

    st.dataframe(
        intelligence.head(10),
        width="stretch"
    )


# ============================================================
# 20. RESEARCH INTERPRETATION
# ============================================================

st.markdown("---")

st.subheader("⚠️ Research Interpretation")

st.info("""
**Important research considerations**

- LPI represents relative assessment performance within the
  relevant assessment cohort.

- LPrI represents observed assessment progression over
  distinct assessment dates.

- LEI represents recorded digital learning engagement patterns
  using VLE interaction evidence.

- LCI represents relative consistency in observed assessment
  performance over time.

- Missing index scores indicate insufficient evidence and are
  not automatically interpreted as zero.

- Index scores are exploratory analytical measures and should
  not be interpreted as validated academic grades, mastery
  measures or causal indicators of learning effectiveness.

- The current prototype uses the OULAD dataset. Its architecture
  is designed with broader platform integration in mind, but
  external platform integrations are not implemented here.
""")


# ============================================================
# 19. FOOTER - NATIVE STREAMLIT COMPONENTS
# ============================================================

st.markdown("---")

with st.container():

    st.markdown(
        "<h3 style='text-align:center;'>🎓 UALIF</h3>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;'>"
        "Unified Adaptive Learning Intelligence Framework"
        "</p>",
        unsafe_allow_html=True
    )

    st.caption(
        "Learning Performance Analysis in Digital Education"
    )

    st.caption(
        "Research Prototype | Open University Learning Analytics Dataset"
    )

    st.markdown("---")

