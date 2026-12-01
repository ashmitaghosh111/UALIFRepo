"""UALIF DLP page: read-only visualization of existing Phase 4 artifacts."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import os
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title='UALIF | Digital Learning Passport', page_icon='📘', layout='wide')
ID = 'unified_learner_id'
FILES = {'Passport':'digital_learning_passport.csv', 'Course':'dlp_course_learning_history.csv', 'Assessment':'dlp_assessment_history.csv', 'Engagement':'dlp_engagement_history.csv'}
REQUIRED = {'Passport':[ID,'code_module','code_presentation','academic_outcome','assessment_records','available_scores','average_assessment_score','total_clicks','interaction_records','assessment_evidence_status','engagement_evidence_status'], 'Course':[ID,'date_registration','date_unregistration','final_result'], 'Assessment':[ID,'date','score','id_assessment','assessment_type'], 'Engagement':[ID,'total_clicks','interaction_records']}
# Preserve the selected appearance across page navigation.
if "ualif_theme_preference" not in st.session_state:
    st.session_state["ualif_theme_preference"] = st.session_state.get("ualif_theme", "Dark")
st.session_state["ualif_theme"] = st.session_state["ualif_theme_preference"]
def save_theme():
    st.session_state["ualif_theme_preference"] = st.session_state["ualif_theme"]

theme_choice = st.sidebar.radio(
    "Dashboard Appearance",
    ["Dark", "Light"],
    horizontal=True,
    key="ualif_theme", on_change=save_theme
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



# Additional controls and static tables follow the selected palette.
st.markdown(f"""<style>
.stDownloadButton button, [data-testid="stTabs"] button {{color:{THEME['text']} !important;}}
.stDownloadButton button {{background:{THEME['card_bg']} !important;border:1px solid {THEME['border']} !important;}}
[role="tablist"] {{border-bottom:1px solid {THEME['border']};}}
[data-testid="stTable"] th, [data-testid="stTable"] td {{color:{THEME['text']} !important;background:{THEME['card_bg']} !important;border-color:{THEME['border']} !important;}}
[data-testid="stTable"] th {{background:{THEME['table_header']} !important;}}
[data-testid="stCaptionContainer"] p {{color:{THEME['subtle']} !important;}}
[data-testid="stWidgetLabel"] p {{color:{THEME['text']} !important;}}
</style>""", unsafe_allow_html=True)
st.sidebar.header('🎓 UALIF Navigation')
st.sidebar.caption('Unified Adaptive Learning Intelligence Framework')
st.sidebar.markdown('---')
st.title('📘 Digital Learning Passport')
st.markdown('<p class="subtitle">Longitudinal learning intelligence | Historical course, assessment and engagement evidence</p>', unsafe_allow_html=True)
st.markdown('---')

@st.cache_data(show_spinner=False)
def load_csv(path, modified):
    return pd.read_csv(path, dtype={ID:'string'})

def locate():
    candidates=[]
    if os.getenv('UALIF_DATA_PATH'):
        candidates.append(Path(os.environ['UALIF_DATA_PATH']))
    for root in Path(__file__).resolve().parents:
        candidates.extend([root/'dataset'/'processed', root/'data'/'processed', root/'processed'])
    return next((p for p in candidates if (p/FILES['Passport']).is_file()), None)

path=locate()
if path is None:
    st.error('DLP data directory not found. Generate Phase 4 artifacts using dlp_builder.py or set UALIF_DATA_PATH to their directory.')
    st.stop()
data={}
for name, filename in FILES.items():
    p=path/filename
    if not p.is_file():
        st.error(f'Missing required artifact: {filename}'); st.stop()
    try:
        df=load_csv(str(p),p.stat().st_mtime_ns)
    except Exception as exc:
        st.error(f'Cannot read {filename}: {exc}'); st.stop()
    missing=set(REQUIRED[name])-set(df.columns)
    if missing:
        st.error(f'{filename} missing columns: {", ".join(sorted(missing))}'); st.stop()
    data[name]=df
passport=data['Passport']
if passport[ID].isna().any() or passport[ID].duplicated().any():
    st.error('Passport contains missing or duplicate learner-context IDs. Validate the Phase 4 output.'); st.stop()
if passport.empty:
    st.warning('No passport records available.'); st.stop()

def fmt(v, decimals=0):
    if pd.isna(v): return 'Unavailable'
    try: return f'{float(v):,.{decimals}f}'
    except (ValueError,TypeError): return str(v)

def table(df):
    if df.empty: st.info('No recorded evidence for this selection.')
    else:
        # Native dataframe uses a canvas and may ignore CSS. Static tables
        # are used here so the custom appearance controls their text and fill.
        st.caption(f'{len(df):,} records | Showing up to 100 rows; export for full evidence.')
        st.table(df.head(100).reset_index(drop=True).style.hide(axis="index"))

def chart(fig):
    fig = apply_chart_theme(fig)
    st.plotly_chart(fig, use_container_width=True, theme=None)

st.sidebar.header('Passport filters')
filtered=passport
for field,label in [('code_module','Course module'),('code_presentation','Presentation')]:
    choices=sorted(filtered[field].dropna().astype(str).unique())
    selection=st.sidebar.selectbox(label,['All']+choices,key='dlp_'+field)
    if selection!='All': filtered=filtered[filtered[field].astype(str)==selection]
st.subheader('Find a Digital Learning Passport')
query = st.text_input('Enter Unified Learner ID', placeholder='11391_AAA_2013J', key='dlp_learner_query').strip()
st.caption('Enter the complete learner-course identifier, including module and presentation. Press Enter to search.')
if not query:
    st.info('Enter a Unified Learner ID to view the passport.')
    st.stop()
matched = filtered[filtered[ID].astype(str).str.casefold() == query.casefold()]
if matched.empty:
    st.warning('No matching learner context found. Check the ID and course filters.')
    st.stop()
uid = matched[ID].iloc[0]
selected={k:v[v[ID]==uid].copy() for k,v in data.items()}
r=selected['Passport'].iloc[0]
st.subheader(f'Passport · {uid}')
st.caption(f"Module {r['code_module']} | Presentation {r['code_presentation']} | Academic outcome: {fmt(r['academic_outcome'])}")
cols=st.columns(4)
for c,label,key,dec in zip(cols,['Assessment records','Average raw score','Recorded VLE clicks','Interaction records'],['assessment_records','average_assessment_score','total_clicks','interaction_records'],[0,2,0,0]):
    c.metric(label,fmt(r[key],dec))
st.write('**Assessment evidence:**',fmt(r['assessment_evidence_status']),' | **Engagement evidence:**',fmt(r['engagement_evidence_status']))
st.caption('Missing evidence is not zero. Raw scores are descriptive, not LPI or LPrI.')
summary,course,assessment,engagement,export=st.tabs(['Passport summary','Course history','Assessment journey','Engagement history','Export passport'])
with summary:
    table(selected['Passport'])
    st.info('This passport represents one learner-course context in OULAD, not a verified lifelong credential or cross-platform record.')
with course:
    st.subheader('Enrolment and academic outcome')
    table(selected['Course'])
    st.caption('Registration and withdrawal dates are relative to the start of the course presentation; negative values can represent pre-course registration.')
    # Optional related contexts, without joining their relative dates into one timeline.
    courses=data['Course']
    if 'id_student' in courses and not selected['Course'].empty:
        student=selected['Course'].iloc[0]['id_student']
        if pd.notna(student):
            st.subheader('Other recorded OULAD course contexts')
            table(courses[(courses['id_student']==student)&(courses[ID]!=uid)])
with assessment:
    st.subheader('Assessment evidence over time')
    a=selected['Assessment'].copy()
    a['date']=pd.to_numeric(a['date'],errors='coerce'); a['score']=pd.to_numeric(a['score'],errors='coerce')
    a=a.sort_values(['date','id_assessment'],na_position='last')
    types=sorted(a['assessment_type'].dropna().astype(str).unique())
    chosen=st.multiselect('Assessment types (empty = all)',types,key='dlp_types')
    if chosen: a=a[a['assessment_type'].astype(str).isin(chosen)]
    valid=a.dropna(subset=['date','score'])
    c1,c2,c3=st.columns(3); c1.metric('Records in view',len(a)); c2.metric('Valid scores',a['score'].count()); c3.metric('Distinct dated score days',valid['date'].nunique())
    if not valid.empty:
        chart(px.scatter(valid,x='date',y='score',color='assessment_type',hover_data=['id_assessment'],labels={'date':'Scheduled assessment day (relative)','score':'Raw assessment score'},color_discrete_sequence=(['#67e8f9','#2dd4bf','#fbbf24','#a5b4fc'] if theme_choice == 'Dark' else ['#0369a1','#0f766e','#b45309','#6d28d9'])))
        daily=valid.groupby('date',as_index=False)['score'].mean()
        chart(px.line(daily,x='date',y='score',markers=True,title='Daily mean raw assessment score',labels={'date':'Scheduled assessment day (relative)','score':'Mean raw score'},color_discrete_sequence=['#2dd4bf' if theme_choice == 'Dark' else '#0f766e']))
    else: st.info('No dated valid assessment scores for this selection.')
    st.caption('The date field is the scheduled assessment day, not necessarily submission day. Raw score changes may reflect different assessment difficulty; they are not the validated progression index.')
    table(a)
with engagement:
    st.subheader('Recorded VLE engagement')
    e=selected['Engagement']; table(e)
    st.caption('The Phase 4 engagement artifact is aggregated at learner-context level. A daily activity timeline cannot be inferred from these totals. Clicks are not learning time or attention.')
    if not e.empty:
        for field,label in [('total_clicks','Recorded clicks'),('interaction_records','Interaction records')]:
            values=pd.to_numeric(e[field],errors='coerce')
            if values.notna().any(): st.metric(label,fmt(values.sum(min_count=1)))
with export:
    st.subheader('Download selected learner evidence')
    buffer=BytesIO()
    with ZipFile(buffer,'w',ZIP_DEFLATED) as z:
        for name,df in selected.items():
            payload=df.to_csv(index=False).encode('utf-8')
            z.writestr(FILES[name],payload)
            st.download_button(f'Download {name} CSV',payload,file_name=FILES[name],mime='text/csv',key='dlp_export_'+name)
    st.download_button('Download complete passport ZIP',buffer.getvalue(),file_name='UALIF_DLP.zip',mime='application/zip')
    st.caption('Exports contain only the selected learner-course context. Use anonymized research records responsibly.')

# Research interpretation and footer, consistent with the overview page.
st.markdown('---')
st.subheader('⚠️ Research Interpretation')
st.info('The DLP preserves observed OULAD evidence. Missing records are not zero; raw scores are not normalized indices. Engagement totals do not establish learning time or causality. External credentials and cross-platform integration remain future work.')
st.markdown('---')
st.markdown("<h3 style='text-align:center;'>🎓 UALIF</h3>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Unified Adaptive Learning Intelligence Framework</p>", unsafe_allow_html=True)
st.caption('Learning Performance Analysis in Digital Education | Research Prototype | OULAD')
