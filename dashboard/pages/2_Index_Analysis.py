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
    page_title="UALIF | Index Analysis",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATA_PATH = PROJECT_ROOT / "dataset" / "processed"

INTELLIGENCE_FILE = (
    DATA_PATH / "unified_learner_intelligence.csv"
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
# 4. LOAD DATA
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
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    return df


if not INTELLIGENCE_FILE.exists():

    st.error(
        f"Dataset not found: {INTELLIGENCE_FILE}"
    )

    st.stop()


try:

    df = load_data()

except Exception as error:

    st.error(f"Unable to load dataset: {error}")
    st.stop()


# ============================================================
# 5. INDEX CONFIGURATION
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
# 6. HEADER
# ============================================================

st.title("📊 UALIF Index Analysis Dashboard")

st.markdown("""
An analytical workspace for examining the four dimensions of
learning intelligence: performance, progression, engagement
and consistency.
""")

st.markdown("---")


# ============================================================
# 7. SIDEBAR FILTERS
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
# 8. OVERALL ANALYTICAL COVERAGE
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
# 9. SELECT INDEX FOR DETAILED ANALYSIS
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
# 10. INDEX DESCRIPTION
# ============================================================

st.markdown(f"### {config['full_name']}")

st.info(config["description"])

st.caption(
    f"Primary evidence: {config['evidence']}"
)


# ============================================================
# 11. INDEX STATISTICS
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
# 12. SCORE DISTRIBUTION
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

    fig_hist.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        font_color="#E2E8F0",
        height=430
    )

    st.plotly_chart(
        fig_hist,
        width="stretch"
    )


with col2:

    fig_box = px.box(
        index_df,
        y=score_column,
        points="outliers",
        title=f"{selected_index} Score Spread"
    )

    fig_box.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        font_color="#E2E8F0",
        height=430
    )

    st.plotly_chart(
        fig_box,
        width="stretch"
    )


st.markdown("---")


# ============================================================
# 13. COURSE-WISE COMPARISON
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
    textposition="outside"
)

fig_course.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0E1117",
    plot_bgcolor="#0E1117",
    font_color="#E2E8F0",
    yaxis_range=[0, 110],
    height=450
)

st.plotly_chart(
    fig_course,
    width="stretch"
)


# ============================================================
# 14. COURSE-PRESENTATION COMPARISON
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
    template="plotly_dark",
    paper_bgcolor="#0E1117",
    plot_bgcolor="#0E1117",
    font_color="#E2E8F0",
    xaxis_tickangle=-45,
    yaxis_range=[0, 110],
    height=500
)

st.plotly_chart(
    fig_presentation,
    width="stretch"
)


st.markdown("---")


# ============================================================
# 15. INDEX SCORE DISTRIBUTION BY COURSE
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

fig_cohort_box.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0E1117",
    plot_bgcolor="#0E1117",
    font_color="#E2E8F0",
    height=500
)

st.plotly_chart(
    fig_cohort_box,
    width="stretch"
)


# ============================================================
# 16. INDEX SCORE EVIDENCE TABLE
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
    index_df[available_display_columns]
    .sort_values(score_column, ascending=False),
    width="stretch",
    hide_index=True
)


# ============================================================
# 17. INDEX INTERPRETATION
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
# 18. DOWNLOAD ANALYTICAL RESULTS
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
    "Index Analysis | Research Prototype | OULAD Dataset"
)