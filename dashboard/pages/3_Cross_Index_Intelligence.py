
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
# 3. THEME CONFIGURATION
# ============================================================

st.sidebar.header("Dashboard Appearance")

theme_choice = st.sidebar.radio(
    "Select Theme",
    ["Dark", "Light"],
    horizontal=True,
    key="cross_index_theme"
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
        --ualif-table-header: {THEME["table_header"]};
        --ualif-button-bg: {THEME["button_bg"]};
        --ualif-button-text: {THEME["button_text"]};
        --ualif-code-bg: {THEME["code_bg"]};

        --ualif-border-width: 1px;
        --ualif-radius: 10px;
        --ualif-radius-small: 7px;
    }}

    /* --------------------------------------------------------
       GLOBAL BACKGROUND
    -------------------------------------------------------- */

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

    /* --------------------------------------------------------
       SIDEBAR
    -------------------------------------------------------- */

    section[data-testid="stSidebar"] {{
        background-color: var(--ualif-sidebar) !important;
        border-right: var(--ualif-border-width) solid var(--ualif-border) !important;
    }}

    section[data-testid="stSidebar"] > div {{
        background-color: var(--ualif-sidebar) !important;
    }}

    /* --------------------------------------------------------
       TEXT
    -------------------------------------------------------- */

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

    /* --------------------------------------------------------
       METRIC CARDS
    -------------------------------------------------------- */

    div[data-testid="stMetric"] {{
        background: var(--ualif-card) !important;
        border: var(--ualif-border-width) solid var(--ualif-border) !important;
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

    /* --------------------------------------------------------
       INPUTS AND SELECTORS
    -------------------------------------------------------- */

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"] > div {{
        background-color: var(--ualif-input) !important;
        border: var(--ualif-border-width) solid var(--ualif-border) !important;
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
        border: var(--ualif-border-width) solid var(--ualif-border) !important;
        border-radius: var(--ualif-radius-small) !important;
    }}

    div[data-baseweb="menu"] li {{
        color: var(--ualif-text) !important;
    }}

    /* --------------------------------------------------------
       RADIO BUTTONS AND CHECKBOXES
    -------------------------------------------------------- */

    div[data-testid="stRadio"] label,
    div[data-testid="stCheckbox"] label {{
        color: var(--ualif-text) !important;
    }}

    /* --------------------------------------------------------
       BUTTONS
    -------------------------------------------------------- */

    div.stButton > button,
    div.stDownloadButton > button {{
        background-color: var(--ualif-button-bg) !important;
        color: var(--ualif-button-text) !important;
        border: var(--ualif-border-width) solid var(--ualif-border) !important;
        border-radius: var(--ualif-radius-small) !important;
        box-shadow: none !important;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }}

    div.stButton > button:hover,
    div.stDownloadButton > button:hover {{
        background-color: var(--ualif-hover) !important;
        border-color: var(--ualif-muted) !important;
        color: var(--ualif-heading) !important;
    }}

    /* --------------------------------------------------------
       ALERTS
    -------------------------------------------------------- */

    div[data-testid="stAlert"] {{
        background-color: var(--ualif-alert) !important;
        border: var(--ualif-border-width) solid var(--ualif-border) !important;
        border-radius: var(--ualif-radius) !important;
        box-shadow: none !important;
    }}

    /* --------------------------------------------------------
       DATAFRAMES AND TABLES
    -------------------------------------------------------- */

    div[data-testid="stDataFrame"],
    div[data-testid="stTable"] {{
        border: var(--ualif-border-width) solid var(--ualif-border) !important;
        border-radius: var(--ualif-radius) !important;
        overflow: hidden !important;
        box-shadow: none !important;
    }}

    /* --------------------------------------------------------
       PLOTLY CHARTS
       Avoid an extra border around charts because Plotly already
       renders its own chart background.
    -------------------------------------------------------- */

    div[data-testid="stPlotlyChart"] {{
        background: transparent !important;
        border: none !important;
        border-radius: 0 !important;
        padding: 0 !important;
        box-shadow: none !important;
    }}

    /* --------------------------------------------------------
       DIVIDERS AND CODE
    -------------------------------------------------------- */

    hr {{
        border: none !important;
        border-top: 1px solid var(--ualif-border-soft) !important;
    }}

    code {{
        background-color: var(--ualif-code-bg) !important;
        color: var(--ualif-text) !important;
        border-radius: 4px;
    }}

    /* --------------------------------------------------------
       FOOTER
    -------------------------------------------------------- */

    .ualif-footer {{
        background-color: var(--ualif-card);
        border: var(--ualif-border-width) solid var(--ualif-border);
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
# 5. SHARED PLOTLY THEME
# ============================================================

def apply_chart_theme(fig, height=450):
    """Apply consistent theme settings to Plotly charts."""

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
        margin=dict(l=35, r=25, t=65, b=45)
    )

    return fig


def safe_correlation(series_a, series_b, method="spearman"):
    """Calculate correlation safely."""

    paired = pd.concat(
        [series_a, series_b],
        axis=1
    ).dropna()

    if len(paired) < 3:
        return np.nan

    if paired.iloc[:, 0].nunique() < 2:
        return np.nan

    if paired.iloc[:, 1].nunique() < 2:
        return np.nan

    return paired.iloc[:, 0].corr(
        paired.iloc[:, 1],
        method=method
    )


# ============================================================
# 6. LOAD DATASET
# ============================================================

@st.cache_data
def load_data(file_path):
    df = pd.read_csv(file_path)

    index_columns = [
        "LPI_score",
        "LPrI_score",
        "LEI_score",
        "LCI_score"
    ]

    for column in index_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    return df


if not DATA_FILE.exists():
    st.error(f"Dataset not found: {DATA_FILE}")
    st.stop()

try:
    df = load_data(DATA_FILE)

except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()


# ============================================================
# 7. INDEX CONFIGURATION AND VALIDATION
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

if df.empty:
    st.error("The dataset contains no learner records.")
    st.stop()


# ============================================================
# 8. HEADER
# ============================================================

st.title("🔗 UALIF Cross-Index Intelligence")

st.markdown(
    """
    Explore relationships between learning performance, progression,
    engagement and consistency.

    This module examines whether different dimensions of learning
    intelligence move together or reveal contrasting learner patterns.
    """
)

st.markdown("---")


# ============================================================
# 9. SIDEBAR FILTERS
# ============================================================

st.sidebar.markdown("---")
st.sidebar.header("Analysis Filters")

modules = sorted(
    df["code_module"].dropna().unique().tolist()
)

selected_modules = st.sidebar.multiselect(
    "Select Course Modules",
    modules,
    default=modules,
    key="cross_index_modules"
)

presentations = sorted(
    df["code_presentation"].dropna().unique().tolist()
)

selected_presentations = st.sidebar.multiselect(
    "Select Course Presentations",
    presentations,
    default=presentations,
    key="cross_index_presentations"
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
# 10. COMMON POPULATION
# ============================================================

common_df = filtered_df.dropna(
    subset=list(INDEX_COLUMNS.values())
).copy()

st.sidebar.markdown("---")

st.sidebar.caption(
    "Correlations using all four indices are calculated on learner "
    "contexts where every index score is available."
)


# ============================================================
# 11. COVERAGE SUMMARY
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
    hover_data=[
        "Available Records",
        "Unavailable Records"
    ]
)

fig_coverage.update_traces(
    texttemplate="%{text:.2f}%",
    textposition="outside",
    cliponaxis=False
)

fig_coverage.update_yaxes(range=[0, 115])

fig_coverage = apply_chart_theme(
    fig_coverage,
    height=420
)

st.plotly_chart(
    fig_coverage,
    use_container_width=True
)

st.markdown("---")


# ============================================================
# 12. CORRELATION ANALYSIS
# ============================================================

st.subheader("Cross-Index Correlation Analysis")

st.markdown(
    """
    Correlation analysis examines the strength and direction of
    relationships between the four UALIF indices.

    The common-population analysis uses the same learner contexts
    across all index pairs, supporting consistent comparisons.
    """
)

correlation_columns = list(INDEX_COLUMNS.values())

correlation_data = common_df[
    correlation_columns
].rename(
    columns={
        value: key
        for key, value in INDEX_COLUMNS.items()
    }
)

index_order = list(INDEX_COLUMNS.keys())

if len(common_df) >= 3:
    spearman_matrix = correlation_data.corr(
        method="spearman"
    )

    pearson_matrix = correlation_data.corr(
        method="pearson"
    )
else:
    spearman_matrix = pd.DataFrame(
        np.nan,
        index=index_order,
        columns=index_order
    )

    pearson_matrix = pd.DataFrame(
        np.nan,
        index=index_order,
        columns=index_order
    )

if len(common_df) < 3:
    st.warning(
        "At least three complete learner records are required "
        "for correlation analysis."
    )

else:
    fig_heatmap = go.Figure(
        data=go.Heatmap(
            z=spearman_matrix.values,
            x=spearman_matrix.columns,
            y=spearman_matrix.index,
            colorscale="RdBu",
            zmid=0,
            zmin=-1,
            zmax=1,
            text=np.round(
                spearman_matrix.values,
                3
            ),
            texttemplate="%{text}",
            colorbar=dict(
                title="Spearman<br>Correlation"
            ),
            hovertemplate=(
                "X: %{x}<br>"
                "Y: %{y}<br>"
                "Correlation: %{z:.4f}"
                "<extra></extra>"
            )
        )
    )

    fig_heatmap = apply_chart_theme(
        fig_heatmap,
        height=550
    )

    fig_heatmap.update_layout(
        title="Spearman Cross-Index Correlation Matrix"
    )

    st.plotly_chart(
        fig_heatmap,
        use_container_width=True
    )


st.subheader("Correlation Coefficients")

st.caption(
    "Spearman correlation measures monotonic association. "
    "Pearson correlation measures linear association. "
    "Undefined correlations are displayed as missing values."
)

correlation_table = []

for i, index_a in enumerate(index_order):
    for index_b in index_order[i + 1:]:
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
    use_container_width=True,
    hide_index=True
)

st.markdown("---")


# ============================================================
# 13. PAIRWISE RELATIONSHIP VISUALIZATION
# ============================================================

st.subheader("Explore Relationships Between Indices")

pair_col1, pair_col2 = st.columns(2)

with pair_col1:
    selected_x = st.selectbox(
        "Select X-Axis Index",
        index_order,
        index=2,
        key="cross_index_x"
    )

with pair_col2:
    available_y = [
        index
        for index in index_order
        if index != selected_x
    ]

    st.selectbox(
        "Select Y-Axis Index",
        available_y,
        key="cross_index_y"
    )

    selected_y = st.session_state["cross_index_y"]

x_column = INDEX_COLUMNS[selected_x]
y_column = INDEX_COLUMNS[selected_y]

pair_df = filtered_df.dropna(
    subset=[x_column, y_column]
).copy()

if len(pair_df) >= 3:
    rho = safe_correlation(
        pair_df[x_column],
        pair_df[y_column],
        method="spearman"
    )

    pearson = safe_correlation(
        pair_df[x_column],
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
            f"{rho:.4f}" if pd.notna(rho) else "N/A"
        )

    with pair_col3:
        st.metric(
            "Pearson Correlation",
            f"{pearson:.4f}" if pd.notna(pearson) else "N/A"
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
        opacity=0.65,
        title=f"{selected_x} vs {selected_y}",
        labels={
            x_column: INDEX_NAMES[selected_x],
            y_column: INDEX_NAMES[selected_y],
            "code_module": "Course Module"
        }
    )

    fig_scatter = apply_chart_theme(
        fig_scatter,
        height=550
    )

    st.plotly_chart(
        fig_scatter,
        use_container_width=True
    )

else:
    st.info(
        "Insufficient paired records for the selected indices."
    )

st.markdown("---")


# ============================================================
# 14. ENGAGEMENT-PERFORMANCE PATTERN ANALYSIS
# ============================================================

st.subheader("Engagement–Performance Patterns")

st.markdown(
    """
    This analysis compares LEI and LPI using the 25th and 75th
    percentiles calculated within the filtered population.

    The resulting groups are exploratory descriptive patterns,
    not validated learner classifications.
    """
)

pattern_df = filtered_df.dropna(
    subset=["LEI_score", "LPI_score"]
).copy()

pattern_counts = pd.DataFrame(
    columns=["Learner Pattern", "Learner Contexts"]
)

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
        .rename_axis("Learner Pattern")
        .reset_index(name="Learner Contexts")
    )

    pattern_counts["Percentage"] = (
        pattern_counts["Learner Contexts"]
        / len(pattern_df) * 100
    )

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

        fig_pattern.update_traces(
            textposition="outside",
            cliponaxis=False
        )

        fig_pattern = apply_chart_theme(
            fig_pattern,
            height=500
        )

        fig_pattern.update_layout(
            xaxis_tickangle=-30
        )

        st.plotly_chart(
            fig_pattern,
            use_container_width=True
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
            template=THEME["plot_template"],
            paper_bgcolor=THEME["background"],
            plot_bgcolor=THEME["card"],
            font=dict(color=THEME["text"]),
            title_font=dict(color=THEME["heading"]),
            legend=dict(
                font=dict(color=THEME["text"]),
                bgcolor=THEME["card"]
            ),
            hoverlabel=dict(
                bgcolor=THEME["card"],
                font=dict(color=THEME["text"])
            ),
            height=500
        )

        st.plotly_chart(
            fig_pie,
            use_container_width=True
        )

    st.subheader("Pattern Summary")

    st.dataframe(
        pattern_counts.round(2),
        use_container_width=True,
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
        use_container_width=True,
        hide_index=True
    )

else:
    st.info(
        "Insufficient paired LEI and LPI records for pattern analysis."
    )

st.markdown("---")


# ============================================================
# 15. COURSE-LEVEL CORRELATION ANALYSIS
# ============================================================

st.subheader("Course-Level Cross-Index Relationships")

st.markdown(
    """
    The following analysis calculates Spearman correlations separately
    for each course-presentation cohort.

    This helps examine whether relationships between learning
    dimensions are consistent across different course contexts.
    """
)

cohort_results = []

for (module, presentation), group in filtered_df.groupby(
    ["code_module", "code_presentation"]
):
    for i, index_a in enumerate(index_order):
        for index_b in index_order[i + 1:]:
            col_a = INDEX_COLUMNS[index_a]
            col_b = INDEX_COLUMNS[index_b]

            paired = group[[col_a, col_b]].dropna()

            rho = safe_correlation(
                paired[col_a],
                paired[col_b],
                method="spearman"
            )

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

    if not valid_cohort_results.empty:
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

        st.subheader("Course-Level Correlation Summary")

        st.dataframe(
            cohort_summary.round(4),
            use_container_width=True,
            hide_index=True
        )

        selected_pair = st.selectbox(
            "Select Index Pair for Course Comparison",
            sorted(
                valid_cohort_results["Index Pair"].unique()
            ),
            key="cohort_index_pair"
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
            title=(
                f"{selected_pair}: "
                "Correlation Across Course Cohorts"
            )
        )

        fig_cohort.update_yaxes(
            range=[-1, 1],
            zeroline=True,
            zerolinewidth=2
        )

        fig_cohort = apply_chart_theme(
            fig_cohort,
            height=500
        )

        fig_cohort.update_layout(
            xaxis_tickangle=-45
        )

        st.plotly_chart(
            fig_cohort,
            use_container_width=True
        )

    else:
        st.info(
            "No course-presentation cohort has enough valid paired "
            "records with variation in both indices to calculate "
            "a Spearman correlation."
        )

else:
    st.info(
        "Course-level correlation results are unavailable."
    )

st.markdown("---")


# ============================================================
# 16. DOWNLOAD RESULTS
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
        use_container_width=True
    )

with download_col2:
    if not pattern_df.empty and "Learner Pattern" in pattern_df.columns:
        pattern_csv = pattern_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Learner Pattern Analysis",
            data=pattern_csv,
            file_name="UALIF_Learner_Patterns.csv",
            mime="text/csv",
            use_container_width=True
        )
    else:
        st.caption(
            "Learner pattern export is unavailable because there "
            "are insufficient paired LEI and LPI records."
        )

if not cohort_corr_df.empty:
    st.download_button(
        "Download Course-Level Correlations",
        data=cohort_corr_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="UALIF_Course_Level_Correlations.csv",
        mime="text/csv",
        use_container_width=True
    )


# ============================================================
# 17. RESEARCH LIMITATIONS
# ============================================================

st.markdown("---")

st.subheader("Research Interpretation and Limitations")

st.info(
    """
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
    """
)


# ============================================================
# 18. FOOTER
# ============================================================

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
