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
    page_title="UALIF | Cross-Index Intelligence",
    page_icon="🔗",
    layout="wide"
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATA_PATH = PROJECT_ROOT / "dataset" / "processed"

DATA_FILE = DATA_PATH / "unified_learner_intelligence.csv"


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
# 4. LOAD DATASET
# ============================================================

@st.cache_data
def load_data():

    df = pd.read_csv(DATA_FILE)

    index_columns = [
        "LPI_score",
        "LPrI_score",
        "LEI_score",
        "LCI_score"
    ]

    for column in index_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    return df


if not DATA_FILE.exists():

    st.error(f"Dataset not found: {DATA_FILE}")

    st.stop()


try:

    df = load_data()

except Exception as error:

    st.error(f"Unable to load dataset: {error}")

    st.stop()


# ============================================================
# 5. INDEX CONFIGURATION
# ============================================================

INDEX_COLUMNS = {
    "LPI": "LPI_score",
    "LPrI": "LPrI_score",
    "LEI": "LEI_score",
    "LCI": "LCI_score"
}

INDEX_NAMES = {
    "LPI": "Learning Performance Index",
    "LPrI": "Learning Progression Index",
    "LEI": "Learning Engagement Index",
    "LCI": "Learning Consistency Index"
}

REQUIRED_COLUMNS = [
    "unified_learner_id",
    "code_module",
    "code_presentation"
] + list(INDEX_COLUMNS.values())

missing_columns = [
    column
    for column in REQUIRED_COLUMNS
    if column not in df.columns
]

if missing_columns:

    st.error(
        f"Required columns are missing: {missing_columns}"
    )

    st.stop()


# ============================================================
# 6. HEADER
# ============================================================

st.title("🔗 UALIF Cross-Index Intelligence")

st.markdown("""
Explore relationships between learning performance, progression,
engagement and consistency.

This module examines whether different dimensions of learning
intelligence move together or reveal contrasting learner patterns.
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

    st.warning("No records match the selected filters.")

    st.stop()


# ============================================================
# 8. COMMON POPULATION
# ============================================================

common_df = filtered_df.dropna(
    subset=list(INDEX_COLUMNS.values())
).copy()

st.sidebar.markdown("---")

st.sidebar.caption(
    "Correlations use learners with all four index scores available."
)


# ============================================================
# 9. COVERAGE SUMMARY
# ============================================================

st.subheader("Cross-Index Evidence Coverage")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Total Learner Contexts",
        f"{len(filtered_df):,}"
    )

with col2:

    st.metric(
        "All Four Indices Available",
        f"{len(common_df):,}"
    )

with col3:

    coverage = (
        len(common_df) / len(filtered_df) * 100
        if len(filtered_df) else 0
    )

    st.metric(
        "Common Population Coverage",
        f"{coverage:.2f}%"
    )


# Individual index availability

availability_data = []

for index_name, column in INDEX_COLUMNS.items():

    available = filtered_df[column].notna().sum()

    availability_data.append({
        "Index": index_name,
        "Full Name": INDEX_NAMES[index_name],
        "Available Records": available,
        "Unavailable Records": len(filtered_df) - available,
        "Coverage (%)": (
            available / len(filtered_df) * 100
            if len(filtered_df) else 0
        )
    })


availability_df = pd.DataFrame(availability_data)

fig_coverage = px.bar(
    availability_df,
    x="Index",
    y="Coverage (%)",
    color="Index",
    text="Coverage (%)",
    title="Analytical Index Evidence Coverage",
    hover_data=["Available Records", "Unavailable Records"]
)

fig_coverage.update_traces(
    texttemplate="%{text:.2f}%",
    textposition="outside"
)

fig_coverage.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0E1117",
    plot_bgcolor="#0E1117",
    font_color="#E2E8F0",
    yaxis_range=[0, 115],
    height=420
)

st.plotly_chart(
    fig_coverage,
    width="stretch"
)


st.markdown("---")


# ============================================================
# 10. CORRELATION ANALYSIS
# ============================================================

st.subheader("Cross-Index Correlation Analysis")

st.markdown("""
Correlation analysis examines the strength and direction of
relationships between the four UALIF indices.

The analysis uses the common population so that every pairwise
relationship is calculated using the same learner contexts.
""")

if len(common_df) < 3:

    st.warning(
        "At least three complete learner records are required "
        "for correlation analysis."
    )

    st.stop()


correlation_data = common_df[
    list(INDEX_COLUMNS.values())
].rename(
    columns={
        value: key
        for key, value in INDEX_COLUMNS.items()
    }
)

spearman_matrix = correlation_data.corr(
    method="spearman"
)

pearson_matrix = correlation_data.corr(
    method="pearson"
)


# Spearman heatmap

fig_heatmap = go.Figure(
    data=go.Heatmap(
        z=spearman_matrix.values,
        x=spearman_matrix.columns,
        y=spearman_matrix.index,
        colorscale="RdBu",
        zmid=0,
        zmin=-1,
        zmax=1,
        text=np.round(spearman_matrix.values, 3),
        texttemplate="%{text}",
        colorbar=dict(
            title="Spearman Correlation"
        )
    )
)

fig_heatmap.update_layout(
    title="Spearman Cross-Index Correlation Matrix",
    template="plotly_dark",
    paper_bgcolor="#0E1117",
    plot_bgcolor="#0E1117",
    font_color="#E2E8F0",
    height=550
)

st.plotly_chart(
    fig_heatmap,
    width="stretch"
)


# Correlation table

st.subheader("Correlation Coefficients")

st.caption(
    "Spearman correlation measures monotonic association. "
    "Pearson correlation measures linear association."
)

correlation_table = []

for i, index_a in enumerate(correlation_data.columns):

    for index_b in correlation_data.columns[i + 1:]:

        correlation_table.append({

            "Index Pair": f"{index_a} – {index_b}",

            "Spearman Correlation": spearman_matrix.loc[
                index_a, index_b
            ],

            "Pearson Correlation": pearson_matrix.loc[
                index_a, index_b
            ],

            "Sample Size": len(common_df)

        })


correlation_df = pd.DataFrame(correlation_table)

st.dataframe(
    correlation_df.round(4),
    width="stretch",
    hide_index=True
)


st.markdown("---")


# ============================================================
# 11. PAIRWISE RELATIONSHIP VISUALIZATION
# ============================================================

st.subheader("Explore Relationships Between Indices")

pair_col1, pair_col2 = st.columns(2)

with pair_col1:

    selected_x = st.selectbox(
        "Select X-Axis Index",
        list(INDEX_COLUMNS.keys()),
        index=2
    )


with pair_col2:

    available_y = [
        index
        for index in INDEX_COLUMNS
        if index != selected_x
    ]

    selected_y = st.selectbox(
        "Select Y-Axis Index",
        available_y
    )


x_column = INDEX_COLUMNS[selected_x]
y_column = INDEX_COLUMNS[selected_y]

pair_df = filtered_df.dropna(
    subset=[x_column, y_column]
).copy()


if len(pair_df) >= 3:

    rho = pair_df[x_column].corr(
        pair_df[y_column],
        method="spearman"
    )

    pearson = pair_df[x_column].corr(
        pair_df[y_column],
        method="pearson"
    )

    pair_col1, pair_col2, pair_col3 = st.columns(3)

    with pair_col1:

        st.metric(
            "Learner Contexts",
            f"{len(pair_df):,}"
        )

    with pair_col2:

        st.metric(
            "Spearman Correlation",
            f"{rho:.4f}"
        )

    with pair_col3:

        st.metric(
            "Pearson Correlation",
            f"{pearson:.4f}"
        )


    fig_scatter = px.scatter(
        pair_df,
        x=x_column,
        y=y_column,
        color="code_module",
        hover_data=[
            "unified_learner_id",
            "code_presentation"
        ],
        opacity=0.55,
        title=f"{selected_x} vs {selected_y}",
        labels={
            x_column: INDEX_NAMES[selected_x],
            y_column: INDEX_NAMES[selected_y]
        }
    )

    fig_scatter.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        font_color="#E2E8F0",
        height=550
    )

    st.plotly_chart(
        fig_scatter,
        width="stretch"
    )

else:

    st.info(
        "Insufficient paired records for the selected indices."
    )


st.markdown("---")


# ============================================================
# 12. ENGAGEMENT-PERFORMANCE PATTERN ANALYSIS
# ============================================================

st.subheader("Engagement–Performance Patterns")

st.markdown("""
This analysis compares LEI and LPI using the 25th and 75th
percentiles calculated within the filtered population.

The resulting groups are exploratory descriptive patterns,
not validated learner classifications.
""")

pattern_df = filtered_df.dropna(
    subset=["LEI_score", "LPI_score"]
).copy()


if len(pattern_df) >= 4:

    lei_q25 = pattern_df["LEI_score"].quantile(0.25)
    lei_q75 = pattern_df["LEI_score"].quantile(0.75)

    lpi_q25 = pattern_df["LPI_score"].quantile(0.25)
    lpi_q75 = pattern_df["LPI_score"].quantile(0.75)


    def classify_pattern(row):

        lei = row["LEI_score"]
        lpi = row["LPI_score"]

        high_engagement = lei >= lei_q75
        low_engagement = lei <= lei_q25

        high_performance = lpi >= lpi_q75
        low_performance = lpi <= lpi_q25

        if high_engagement and high_performance:

            return "High Engagement + High Performance"

        elif low_engagement and low_performance:

            return "Low Engagement + Low Performance"

        elif high_engagement and low_performance:

            return "High Engagement + Low Performance"

        elif low_engagement and high_performance:

            return "Low Engagement + High Performance"

        else:

            return "Mixed / Intermediate"


    pattern_df["Learner Pattern"] = pattern_df.apply(
        classify_pattern,
        axis=1
    )


    pattern_counts = (
        pattern_df["Learner Pattern"]
        .value_counts()
        .reset_index()
    )

    pattern_counts.columns = [
        "Learner Pattern",
        "Learner Contexts"
    ]


    pattern_col1, pattern_col2 = st.columns(2)

    with pattern_col1:

        fig_pattern = px.bar(
            pattern_counts,
            x="Learner Pattern",
            y="Learner Contexts",
            color="Learner Pattern",
            text="Learner Contexts",
            title="Learner Pattern Distribution"
        )

        fig_pattern.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0E1117",
            plot_bgcolor="#0E1117",
            font_color="#E2E8F0",
            xaxis_tickangle=-30,
            height=500
        )

        st.plotly_chart(
            fig_pattern,
            width="stretch"
        )


    with pattern_col2:

        fig_pie = px.pie(
            pattern_counts,
            names="Learner Pattern",
            values="Learner Contexts",
            title="Proportion of Learner Patterns",
            hole=0.45
        )

        fig_pie.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0E1117",
            font_color="#E2E8F0",
            height=500
        )

        st.plotly_chart(
            fig_pie,
            width="stretch"
        )


    st.subheader("Pattern Summary")

    pattern_counts["Percentage"] = (
        pattern_counts["Learner Contexts"]
        / len(pattern_df) * 100
    )

    st.dataframe(
        pattern_counts.round(2),
        width="stretch",
        hide_index=True
    )


    st.subheader("Learner Pattern Records")

    st.dataframe(
        pattern_df[
            [
                "unified_learner_id",
                "code_module",
                "code_presentation",
                "LPI_score",
                "LEI_score",
                "Learner Pattern"
            ]
        ],
        width="stretch",
        hide_index=True
    )


else:

    st.info(
        "Insufficient paired LEI and LPI records for pattern analysis."
    )


st.markdown("---")


# ============================================================
# 13. COURSE-LEVEL CORRELATION ANALYSIS
# ============================================================

st.subheader("Course-Level Cross-Index Relationships")

st.markdown("""
The following analysis calculates Spearman correlations separately
for each course-presentation cohort.

This helps examine whether relationships between learning
dimensions are consistent across different course contexts.
""")

cohort_results = []

index_names = list(INDEX_COLUMNS.keys())

for (module, presentation), group in filtered_df.groupby(
    ["code_module", "code_presentation"]
):

    for i, index_a in enumerate(index_names):

        for index_b in index_names[i + 1:]:

            col_a = INDEX_COLUMNS[index_a]
            col_b = INDEX_COLUMNS[index_b]

            paired = group[[col_a, col_b]].dropna()

            if len(paired) >= 3:

                rho = paired[col_a].corr(
                    paired[col_b],
                    method="spearman"
                )

            else:

                rho = np.nan


            cohort_results.append({

                "Course Module": module,

                "Course Presentation": presentation,

                "Index Pair": f"{index_a} – {index_b}",

                "Spearman Correlation": rho,

                "Sample Size": len(paired)

            })


cohort_corr_df = pd.DataFrame(cohort_results)

if not cohort_corr_df.empty:

    valid_cohort_results = cohort_corr_df.dropna(
        subset=["Spearman Correlation"]
    )

    cohort_summary = (
        valid_cohort_results
        .groupby("Index Pair")["Spearman Correlation"]
        .agg(
            Mean="mean",
            Median="median",
            Minimum="min",
            Maximum="max",
            Cohorts="count"
        )
        .reset_index()
    )

    st.dataframe(
        cohort_summary.round(4),
        width="stretch",
        hide_index=True
    )


    selected_pair = st.selectbox(
        "Select Index Pair for Course Comparison",
        sorted(valid_cohort_results["Index Pair"].unique())
    )

    selected_cohort_data = valid_cohort_results[
        valid_cohort_results["Index Pair"] == selected_pair
    ].copy()

    selected_cohort_data["Cohort"] = (
        selected_cohort_data["Course Module"].astype(str)
        + " - "
        + selected_cohort_data["Course Presentation"].astype(str)
    )

    fig_cohort = px.bar(
        selected_cohort_data,
        x="Cohort",
        y="Spearman Correlation",
        color="Course Module",
        hover_data=["Sample Size"],
        title=f"{selected_pair}: Correlation Across Course Cohorts"
    )

    fig_cohort.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        font_color="#E2E8F0",
        yaxis_range=[-1, 1],
        xaxis_tickangle=-45,
        height=500
    )

    st.plotly_chart(
        fig_cohort,
        width="stretch"
    )

else:

    st.info(
        "Course-level correlation results are unavailable."
    )


st.markdown("---")


# ============================================================
# 14. DOWNLOAD RESULTS
# ============================================================

st.subheader("Export Cross-Index Analysis")

download_col1, download_col2 = st.columns(2)

with download_col1:

    correlation_csv = correlation_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Cross-Index Correlations",
        data=correlation_csv,
        file_name="UALIF_Cross_Index_Correlations.csv",
        mime="text/csv",
        width="stretch"
    )


with download_col2:

    if "pattern_df" in locals() and not pattern_df.empty:

        pattern_csv = pattern_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Learner Pattern Analysis",
            data=pattern_csv,
            file_name="UALIF_Learner_Patterns.csv",
            mime="text/csv",
            width="stretch"
        )


if not cohort_corr_df.empty:

    st.download_button(
        "Download Course-Level Correlations",
        data=cohort_corr_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="UALIF_Course_Level_Correlations.csv",
        mime="text/csv",
        width="stretch"
    )


# ============================================================
# 15. RESEARCH LIMITATIONS
# ============================================================

st.markdown("---")

st.subheader("Research Interpretation and Limitations")

st.info("""
**Cross-Index Interpretation**

- Correlation indicates association, not causation.
- The four indices represent different dimensions of learning.
- Statistical significance should not be confused with practical
  importance.
- The common-population analysis excludes learner contexts where
  one or more indices are unavailable.
- Engagement represents recorded OULAD VLE activity, not direct
  evidence of attention or learning effectiveness.
- Learner pattern thresholds are exploratory percentile-based
  classifications, not validated intervention thresholds.
- Course-level correlations can differ across cohorts.
""")

st.markdown("---")

st.markdown(
    "### 🎓 UALIF – Unified Adaptive Learning Intelligence Framework"
)

st.caption(
    "Learning Performance Analysis in Digital Education"
)

st.caption(
    "Cross-Index Intelligence | Research Prototype | OULAD Dataset"
)
