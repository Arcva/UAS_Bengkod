from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Prediksi Pindah Kerja',page_icon='📊',layout='wide')
st.title('Prediksi Keinginan Pindah Kerja')
st.caption('Prototipe akademik — bukan dasar keputusan perekrutan atau penilaian individu.')
@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).with_name('voting_model.joblib'))
try:
    artifact=load_model()
except FileNotFoundError:
    st.error('Jalankan notebook eksperimen terlebih dahulu untuk menghasilkan voting_model.joblib.')
    st.stop()
if artifact.get('name') != 'Voting / Tuning' or artifact.get('metrics', {}).get('skenario') != 'Tuning' or artifact.get('metrics', {}).get('model') != 'Voting':
    st.error('Artifact tidak sesuai. Ekspor ulang model Voting / Tuning dari notebook.')
    st.stop()
st.sidebar.header('Model deployment')
st.sidebar.caption('Voting Classifier — Preprocessing + Hyperparameter Tuning')
st.sidebar.write(artifact['name'])
for metric in ['accuracy','precision','recall','f1']:
    st.sidebar.metric(metric, f"{artifact['metrics'][metric]:.2%}")
values={}
with st.form('prediction'):
    cols=st.columns(2)
    for i,(name,spec) in enumerate(artifact['schema'].items()):
        with cols[i%2]:
            label=name.replace('_',' ').title()
            if spec['type']=='numeric': values[name]=st.number_input(label,value=spec['default'])
            elif spec['type']=='text': values[name]=st.text_input(label,value=spec['default'])
            else: values[name]=st.selectbox(label,[None]+spec['options'],format_func=lambda x:'Tidak diketahui' if x is None else x)
    submitted=st.form_submit_button('Prediksi')
if submitted:
    import numpy as np
    X=pd.DataFrame([values]).replace({None:np.nan})
    model=artifact['pipeline']
    try:
        pred=int(model.predict(X)[0]); proba=model.predict_proba(X)[0]
        st.subheader('Hasil prediksi')
        st.info('Ingin pindah kerja' if pred==1 else 'Tidak ingin pindah kerja')
        # Probabilitas berdasarkan urutan classes_, tanpa grafik berbasis PyArrow.
        probabilities = dict(zip(model.classes_, proba))
        for cls, label in [(0, 'Tidak ingin pindah kerja'), (1, 'Ingin pindah kerja')]:
            probability = float(probabilities[cls])
            st.metric(label, f'{probability:.2%}')
            st.progress(probability)
        st.caption('Probabilitas model bukan kepastian dan belum tentu terkalibrasi.')
    except (ValueError,TypeError) as e: st.error(f'Input tidak dapat diproses: {e}')
