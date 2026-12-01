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
# 3. THEME SELECTION AND DYNAMIC STYLING
# ============================================================

# The selected theme is stored in Streamlit session state and remains
# selected while the user navigates or interacts with the dashboard.
theme_choice = st.sidebar.radio(
    "Dashboard appearance",
    ["Dark", "Light"],
    horizontal=True,
    key="ualif_theme"
)

if theme_choice == "Dark":
    THEME = {
        "app_bg": "#0E1117",
        "sidebar_bg": "#171E2B",
        "card_bg": "#1C2638",
        "border": "#334155",
        "text": "#F1F5F9",
        "heading": "#F8FAFC",
        "muted": "#CBD5E1",
        "subtle": "#94A3B8",
        "metric_value": "#FFFFFF",
        "alert_bg": "#1C2638",
        "plotly_template": "plotly_dark",
    }
else:
    THEME = {
        "app_bg": "#F7F9FC",
        "sidebar_bg": "#FFFFFF",
        "card_bg": "#FFFFFF",
        "border": "#D9E1EC",
        "text": "#243247",
        "heading": "#142238",
        "muted": "#475569",
        "subtle": "#64748B",
        "metric_value": "#142238",
        "alert_bg": "#EEF4FA",
        "plotly_template": "plotly_white",
    }

st.markdown(f"""
<style>
.stApp {{
    background-color: {THEME["app_bg"]};
    color: {THEME["text"]};
}}
[data-testid="stAppViewContainer"] {{
    background-color: {THEME["app_bg"]};
}}
section[data-testid="stSidebar"] {{
    background-color: {THEME["sidebar_bg"]};
    border-right: 1px solid {THEME["border"]};
}}
section[data-testid="stSidebar"] > div {{
    background-color: {THEME["sidebar_bg"]};
}}
section[data-testid="stSidebar"] * {{
    color: {THEME["text"]};
}}
h1, h2, h3, h4 {{
    color: {THEME["heading"]} !important;
}}
p, label, span, li {{
    color: {THEME["text"]};
}}
div[data-testid="stMetric"] {{
    background-color: {THEME["card_bg"]};
    border: 1px solid {THEME["border"]};
    padding: 20px 18px;
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.10);
}}
div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p {{
    color: {THEME["muted"]} !important;
    font-size: 14px !important;
}}
div[data-testid="stMetricValue"] {{
    color: {THEME["metric_value"]} !important;
    font-size: 30px !important;
    font-weight: 700 !important;
}}
div[data-testid="stMetricDelta"] {{
    font-size: 12px !important;
}}
.subtitle {{
    color: {THEME["subtle"]};
    font-size: 15px;
    line-height: 1.6;
}}
hr {{
    border-color: {THEME["border"]};
    margin-top: 25px;
    margin-bottom: 25px;
}}
div[data-testid="stAlert"] {{
    background-color: {THEME["alert_bg"]};
    border: 1px solid {THEME["border"]};
    border-radius: 10px;
}}
header[data-testid="stHeader"],
div[data-testid="stToolbar"],
div[data-testid="stDecoration"],
.stAppHeader {{
    background-color: {THEME["app_bg"]} !important;
}}
header[data-testid="stHeader"] button {{
    color: {THEME["text"]} !important;
}}
/* Keep form controls readable in both themes. */
.stTextInput input, .stTextArea textarea, .stNumberInput input {{
    color: {THEME["text"]} !important;
}}
</style>
""", unsafe_allow_html=True)


# ============================================================

# 4. LOAD DATASETS
# ============================================================

@st.cache_data
def load_csv(file_path):

    if not file_path.exists():
        return None

    return pd.read_csv(file_path)


intelligence = load_csv(INTELLIGENCE_FILE)
xai_data = load_csv(XAI_FILE)
recommendation_data = load_csv(RECOMMENDATION_FILE)


# ============================================================
# 5. DATA VALIDATION
# ============================================================

if intelligence is None:

    st.error("Unified learner intelligence dataset was not found.")
    st.code(str(INTELLIGENCE_FILE))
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
# 6. INDEX CONFIGURATION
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
# 7. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown("""
<h2 style="color:{THEME["heading"]};">🎓 UALIF Navigation</h2>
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
# 8. DASHBOARD HEADER
# ============================================================

st.markdown("""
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
# 9. LEARNER OVERVIEW
# ============================================================

st.subheader("📊 Learner Intelligence Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Learner Contexts",
        f"{total_learners:,}"
    )

with col2:
    percentage = all_four_available / total_learners * 100
    st.metric(
        "All Four Indices Available",
        f"{all_four_available:,}",
        delta=f"{percentage:.2f}%"
    )

with col3:
    engagement_count = index_availability["LEI"]
    engagement_percentage = engagement_count / total_learners * 100

    st.metric(
        "Engagement Evidence Available",
        f"{engagement_count:,}",
        delta=f"{engagement_percentage:.2f}%"
    )

with col4:
    performance_count = index_availability["LPI"]
    performance_percentage = performance_count / total_learners * 100

    st.metric(
        "Performance Evidence Available",
        f"{performance_count:,}",
        delta=f"{performance_percentage:.2f}%"
    )


# ============================================================
# 10. FOUR ANALYTICAL INDEX CARDS
# ============================================================

st.markdown("---")
st.subheader("🧠 Learning Intelligence Dimensions")

index_cards = st.columns(4)

for (index_name, column), card in zip(
    index_columns.items(), index_cards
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
            st.metric(index_name, "N/A")

        st.caption(index_descriptions[index_name])


# ============================================================
# 11. EVIDENCE COVERAGE ANALYSIS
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
        "Unavailable": "#475569"
    }
)

fig_coverage.update_layout(
    template=THEME["plotly_template"],
    paper_bgcolor=THEME["app_bg"],
    plot_bgcolor=THEME["app_bg"],
    font_color=THEME["text"],
    height=420
)

st.plotly_chart(fig_coverage, width="stretch")


# ============================================================
# 12. INDEX SCORE DISTRIBUTION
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

        fig_histogram.update_layout(
            template=THEME["plotly_template"],
            paper_bgcolor=THEME["app_bg"],
            plot_bgcolor=THEME["app_bg"],
            font_color=THEME["text"],
            height=400
        )

        st.plotly_chart(fig_histogram, width="stretch")

    with chart_col2:

        fig_box = px.box(
            y=index_scores,
            title=f"{selected_index} Statistical Distribution",
            labels={"y": "Index Score"},
            color_discrete_sequence=["#A78BFA"]
        )

        fig_box.update_layout(
            template=THEME["plotly_template"],
            paper_bgcolor=THEME["app_bg"],
            plot_bgcolor=THEME["app_bg"],
            font_color=THEME["text"],
            height=400
        )

        st.plotly_chart(fig_box, width="stretch")

else:

    st.warning("No scores available for the selected index.")


# ============================================================
# 13. STATISTICAL SUMMARY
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

st.dataframe(
    summary_df,
    width="stretch",
    hide_index=True
)


# ============================================================
# 14. MULTIDIMENSIONAL EVIDENCE AVAILABILITY
# ============================================================

st.markdown("---")
st.subheader("🔍 Multidimensional Evidence Availability")

availability_columns = list(index_columns.values())

intelligence["index_availability_group"] = (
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
    intelligence["index_availability_group"]
    .value_counts()
    .reset_index()
)

availability_summary.columns = [
    "Evidence Combination",
    "Learner Contexts"
]

fig_availability = px.pie(
    availability_summary,
    names="Evidence Combination",
    values="Learner Contexts",
    hole=0.48,
    title="Distribution of Learner Evidence Coverage",
    color_discrete_sequence=[
        "#38BDF8",
        "#A78BFA",
        "#F59E0B",
        "#22C55E",
        "#64748B"
    ]
)

fig_availability.update_layout(
    template=THEME["plotly_template"],
    paper_bgcolor=THEME["app_bg"],
    font_color=THEME["text"],
    height=450
)

st.plotly_chart(fig_availability, width="stretch")


# ============================================================
# 15. RECOMMENDATION ENGINE
# ============================================================

st.markdown("---")
st.subheader("💡 Recommendation Engine Overview")

if recommendation_data is not None:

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
                "NOT_ASSIGNED": "#64748B"
            }
        )

        fig_priority.update_layout(
            template=THEME["plotly_template"],
            paper_bgcolor=THEME["app_bg"],
            plot_bgcolor=THEME["app_bg"],
            font_color=THEME["text"],
            showlegend=False,
            height=400
        )

        st.plotly_chart(fig_priority, width="stretch")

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

else:

    st.warning("Recommendation dataset is unavailable.")


# ============================================================
# 16. EXPLAINABLE AI MODULE
# ============================================================

st.markdown("---")
st.subheader("🔎 Explainable AI Module")

if xai_data is not None:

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

    st.success(
        "The UALIF Explainable AI module output has been loaded successfully."
    )

    st.caption(
        "The current implementation uses transparent, rule-based "
        "explanations of index components. It is not a SHAP-based "
        "or predictive model explanation."
    )

else:

    st.warning("XAI explanation dataset is unavailable.")


# ============================================================
# 17. DATASET INFORMATION
# ============================================================

st.markdown("---")

with st.expander("📂 View Dataset Information"):

    st.markdown("### Unified Learner Intelligence Dataset")

    st.write(f"Number of learner contexts: {len(intelligence):,}")
    st.write(f"Number of attributes: {len(intelligence.columns)}")

    duplicates = intelligence[
        "unified_learner_id"
    ].duplicated().sum()

    st.write(f"Duplicate learner-context identifiers: {duplicates}")

    st.markdown("### Available Attributes")
    st.write(list(intelligence.columns))

    st.markdown("### Sample Records")

    st.dataframe(
        intelligence.head(10),
        width="stretch"
    )


# ============================================================
# 18. RESEARCH INTERPRETATION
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

