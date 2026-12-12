import calendar
import pandas as pd
import streamlit as st
from assessment import load_artifacts, predict, reported_severity, LABELS

st.set_page_config(page_title='Indonesia Disaster Assessment', page_icon='🌏', layout='wide')

@st.cache_resource
def get_artifacts():
    return load_artifacts()

try:
    bundle, history, locations = get_artifacts()
except Exception as exc:
    st.error('Unable to load the model artifacts. Check the files and dependency versions.')
    st.exception(exc)
    st.stop()

st.caption('GROUP 5  /  DATA MINING RESEARCH PROTOTYPE')
st.title('Indonesia Disaster Severity Assessment')
st.write('Explore potential disaster severity using historical BNPB records, or calculate severity from known reported impacts.')
st.warning('Academic demonstration only. This is not an official BNPB classification, emergency warning, or a basis for safety decisions.')
a, b, c = st.columns(3)
a.metric('Classifier', bundle['model'])
b.metric('Research experiment', 'D · Balanced stratified')
c.metric('Historical cutoff', bundle['history_end'])

st.subheader('1. Disaster scenario')
a, b = st.columns(2)
province = a.selectbox('Province', sorted(locations.province.unique()))
local = locations[locations.province.eq(province)].sort_values(['city', 'city_id'])
# Keep IDs visible because some city names occur under multiple IDs.
options = list(local[['city_id', 'city']].itertuples(index=False, name=None))
city_id, city = b.selectbox('City / regency', options, format_func=lambda x: f'{x[1]} ({x[0]})')
a, b = st.columns(2)
hazard = a.selectbox('Disaster type', bundle['disaster_types'])
month = b.selectbox('Month', range(1, 13), format_func=lambda m: calendar.month_name[m])
st.caption(f'Model assessment assumes a hypothetical event after {bundle["history_end"]}; it does not predict whether a disaster occurs.')

st.subheader('2. Assessment method')
mode = st.radio('Choose available information', ['Predict using historical patterns', 'Calculate from reported impacts', 'Compare both'], horizontal=True)
counts = None
if mode != 'Predict using historical patterns':
    st.info('Enter known counts only. Zero means no reported impact, not unknown. These counts are used only for the formula, never as Random Forest inputs.')
    known = st.checkbox('All six impact counts are known', value=False)
    a, b, c = st.columns(3)
    deaths = a.number_input('Deaths', min_value=0, step=1, value=0)
    missing = b.number_input('Missing persons', min_value=0, step=1, value=0)
    injured = c.number_input('Injured persons', min_value=0, step=1, value=0)
    damaged = a.number_input('Damaged houses', min_value=0, step=1, value=0)
    flooded = b.number_input('Flooded houses', min_value=0, step=1, value=0)
    facilities = c.number_input('Damaged facilities', min_value=0, step=1, value=0)
    if known:
        counts = (deaths, missing, injured, damaged, flooded, facilities)


def show_label(label):
    # High-contrast result panel, independent of Streamlit's theme.
    palette = {
        'Low': ('#6EE7B7', '#102D27', '#248566'),
        'Moderate': ('#FCD34D', '#30270F', '#A87920'),
        'High': ('#FDA4AF', '#351B25', '#BE5267'),
    }
    accent, background, border = palette[label]
    st.markdown(
        f"""
        <div style="background:{background}; border:1px solid {border};
                    border-left:6px solid {accent}; border-radius:16px;
                    padding:26px 24px; margin:10px 0 14px; text-align:center;">
            <div style="color:{accent}; font-size:13px; font-weight:700;
                        letter-spacing:0.18em; text-transform:uppercase;">
                Severity assessment
            </div>
            <div style="color:{accent}; font-size:clamp(32px, 6vw, 64px);
                        font-weight:850; line-height:1.12; letter-spacing:0.025em;
                        margin:10px 0 6px; overflow-wrap:anywhere;">
                {label.upper()}
            </div>
            <div style="color:#E2E8F0; font-size:16px; font-weight:500;">
                {label} severity
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption('Research-defined category; Low does not mean safe.')

if st.button('Assess disaster severity', type='primary', use_container_width=True):
    if mode != 'Predict using historical patterns' and counts is None:
        st.error('Confirm that all impact counts are known before calculating reported severity.')
    else:
        st.subheader('3. Assessment results')
        st.caption(f'{city} · {province} · {hazard} · {calendar.month_name[month]}')
        if mode != 'Calculate from reported impacts':
            label, scores, count, mean, found = predict(bundle, history, province, city_id, hazard, month)
            st.markdown('#### Random Forest prediction')
            show_label(label)
            a, b = st.columns(2)
            a.metric('Historical records', count)
            b.metric('Mean historical impact score', f'{mean:.3f}')
            if not found:
                st.warning('No matching historical province/hazard records. The model uses zero historical features; interpret cautiously.')
            for name in LABELS:
                score = float(scores.get(name, 0))
                st.write(f'{name}: {score:.1%}')
                st.progress(score)
            st.caption('Uncalibrated model scores, not probabilities of real-world disaster outcomes. The model was trained with oversampling.')
        if counts is not None:
            label, score, casualties, property_impact = reported_severity(bundle['thresholds'], *counts)
            st.markdown('#### Reported-impact classification (formula)')
            show_label(label)
            a, b, c = st.columns(3)
            a.metric('Impact score', f'{score:.3f}')
            b.metric('Reported human impact', casualties)
            c.metric('Reported property impact', property_impact)
            low, high = bundle['thresholds']
            st.caption(f'Low cutoff: {low:.4f}; High cutoff: {high:.4f}. Any death or missing person triggers High. The property sum may include overlapping counts.')
        if mode == 'Compare both':
            st.info('The two results answer different questions: potential severity based on historical patterns versus the category calculated from known impacts. A difference is not automatically a model error for a hypothetical scenario.')

with st.expander('About the methodology'):
    st.write('The model uses province, city ID, disaster type, month, historical record count and historical mean impact score. Current-event casualty and damage counts are excluded to avoid target leakage.')
    st.latex(r'S=\ln(1+C)+\ln(1+D)')
    st.write('C is the sum of deaths, missing persons and injuries. D is the sum of damaged houses, flooded houses and damaged facilities. The thresholds were calibrated in V4 and are not official standards.')
    st.write('V4 balanced stratified evaluation measures mixed-year classification, not validated future forecasting. The historical records contain fractional-to-zero corrections, and environmental exposure and hazard intensity are not represented.')
    st.markdown('[Original Kaggle dataset](https://www.kaggle.com/datasets/maudiana/indonesia-natural-disaster-dataset-bnpb-records)')
