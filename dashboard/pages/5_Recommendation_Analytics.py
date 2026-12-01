import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="UALIF | Recommendation Analytics",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Recommendation Analytics")
st.caption(
    "Explore UALIF's rule-based recommendation engine, "
    "learner support priorities and evidence-based suggestions."
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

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


try:
    details_df, summary_df = load_data()

except FileNotFoundError as e:
    st.error(f"Required recommendation data file not found: {e}")
    st.stop()


# --------------------------------------------------
# DATA VALIDATION
# --------------------------------------------------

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


# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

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

    if selected_modules:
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

    if selected_presentations:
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

if selected_priorities:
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

if selected_categories:
    filtered_df = filtered_df[
        filtered_df["category"].astype(str).isin(selected_categories)
    ]


# --------------------------------------------------
# KPI OVERVIEW
# --------------------------------------------------

st.subheader("Recommendation Overview")

total_records = len(filtered_df)

unique_learners = (
    filtered_df["unified_learner_id"].nunique()
)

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


# --------------------------------------------------
# PRIORITY ANALYSIS
# --------------------------------------------------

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

    fig_priority.update_layout(
        xaxis_title="Priority Level",
        yaxis_title="Number of Recommendations"
    )

    st.plotly_chart(fig_priority, width="stretch")

else:
    st.info("No recommendation records match the selected filters.")


# --------------------------------------------------
# CATEGORY ANALYSIS
# --------------------------------------------------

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

    fig_category.update_layout(
        yaxis_title="Recommendation Category",
        xaxis_title="Number of Recommendations",
        height=550
    )

    st.plotly_chart(fig_category, width="stretch")


# --------------------------------------------------
# INDEX-WISE RECOMMENDATION ANALYSIS
# --------------------------------------------------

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

    st.plotly_chart(fig_index, width="stretch")


# --------------------------------------------------
# COURSE-WISE ANALYSIS
# --------------------------------------------------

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

        fig_course.update_layout(
            xaxis_title="Course Module",
            yaxis_title="Recommendation Count"
        )

        st.plotly_chart(fig_course, width="stretch")


# --------------------------------------------------
# LEARNER SEARCH
# --------------------------------------------------

st.divider()

st.subheader("5. Individual Learner Recommendations")

learner_id = st.text_input(
    "Enter Unified Learner ID",
    placeholder="Example: 11391_AAA_2013J"
)

if learner_id:

    learner_data = filtered_df[
        filtered_df["unified_learner_id"]
        .astype(str)
        .str.contains(learner_id, case=False, na=False)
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
                    st.write(row.get("evidence_based_rationale"))

                if "interpretation_limitation" in learner_data.columns:
                    st.markdown("**Interpretation Limitation**")
                    st.info(row.get("interpretation_limitation"))

                if "code_module" in learner_data.columns:
                    st.caption(
                        f"Course: {row.get('code_module')} | "
                        f"Presentation: {row.get('code_presentation')}"
                    )


# --------------------------------------------------
# RECOMMENDATION DATA TABLE
# --------------------------------------------------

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

st.dataframe(
    filtered_df[display_columns],
    width="stretch",
    hide_index=True
)


# --------------------------------------------------
# DOWNLOAD REPORT
# --------------------------------------------------

st.subheader("7. Export Recommendation Analysis")

csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Recommendation Analysis CSV",
    data=csv_data,
    file_name="UALIF_Recommendation_Analytics.csv",
    mime="text/csv"
)


# --------------------------------------------------
# RESEARCH INTERPRETATION
# --------------------------------------------------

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

st.success("UALIF Recommendation Analytics loaded successfully.")