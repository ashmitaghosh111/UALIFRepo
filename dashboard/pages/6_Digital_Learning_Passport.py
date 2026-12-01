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
query=st.sidebar.text_input('Search Unified Learner ID',placeholder='11391_AAA_2013J').strip()
if query: filtered=filtered[filtered[ID].str.contains(query,case=False,regex=False,na=False)]
if filtered.empty:
    st.info('No matching learner contexts. Change the filters.'); st.stop()
ids=sorted(filtered[ID].tolist())
uid=st.selectbox('Select learner-course context',ids,index=ids.index('11391_AAA_2013J') if '11391_AAA_2013J' in ids else 0)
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
