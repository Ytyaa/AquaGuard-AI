"""Streamlit-интерфейс AquaGuard AI."""
from datetime import date
from hashlib import sha256
from pathlib import Path
from io import BytesIO
import pandas as pd
import streamlit as st
from PIL import Image
from src.detector import load_model, detect, count_objects
from src.analytics import summarize
from src.visualization import render_dashboard

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='AquaGuard AI', page_icon='🌊', layout='wide')
st.title('🌊 AquaGuard AI')
st.caption('Мониторинг подводного мусора по фотографиям • FathomNet / YOLOv8x')

@st.cache_resource
def get_model():
    return load_model()

mode = st.sidebar.radio('Режим работы', ['Анализ снимков (ML)', 'Демо аналитики (синтетика)'])
threshold = st.sidebar.number_input('Порог: объектов мусора на снимок', min_value=0.1,
                                    max_value=100.0, value=2.0, step=0.1)
min_images = st.sidebar.number_input('Минимум снимков на обследование', min_value=1,
                                     max_value=100, value=3)

if mode == 'Демо аналитики (синтетика)':
    st.warning('Учебные искусственные данные. Это не предсказания нейросети и не реальные наблюдения.')
    rows = pd.read_csv(ROOT / 'data/demo_observations.csv').to_dict('records')
    render_dashboard(st, summarize(rows, threshold, min_images))
else:
    if 'rows' not in st.session_state:
        st.session_state.rows = []
        st.session_state.processed_keys = set()
        st.session_state.previews = []
        st.session_state.objects = []
        st.session_state.confidence = None
    if st.sidebar.button('Очистить текущую сессию'):
        for key in ['rows', 'processed_keys', 'previews', 'objects', 'confidence']:
            del st.session_state[key]
        st.rerun()
    site = st.text_input('Название участка', 'Участок A').strip()
    day = st.date_input('Дата обследования', value=date.today())
    confidence = st.slider('Порог уверенности модели', 0.05, 0.95, 0.25, 0.05)
    files = st.file_uploader('Загрузите фотографии одного обследования',
                             type=['jpg', 'jpeg', 'png'], accept_multiple_files=True)
    if st.button('Проанализировать снимки', type='primary', disabled=not files or not site):
        if st.session_state.confidence is not None and abs(confidence - st.session_state.confidence) > 1e-8:
            st.error('Для сопоставимости используйте прежний порог уверенности или очистите сессию.')
        else:
            try:
                with st.spinner('Загрузка модели. При первом запуске скачиваются веса.'):
                    model = get_model()
                progress = st.progress(0)
                for i, file in enumerate(files):
                    raw = file.getvalue()
                    digest = sha256(raw).hexdigest()
                    key = (site, str(day), digest)
                    if key not in st.session_state.processed_keys:
                        try:
                            image = Image.open(BytesIO(raw))
                            detections, annotated = detect(model, image, confidence)
                            trash, biota = count_objects(detections)
                            image_id = f'{file.name} [{digest[:12]}]'
                            st.session_state.rows.append(dict(site=site, date=str(day), image=image_id,
                                                              trash=trash, biota=biota))
                            for obj in detections:
                                st.session_state.objects.append(dict(site=site, date=str(day), image=image_id, **obj))
                            st.session_state.previews.append((image_id, annotated, trash, biota))
                            st.session_state.processed_keys.add(key)
                            st.session_state.confidence = confidence
                        except Exception as exc:
                            st.error(f'{file.name}: {exc}')
                    else:
                        st.info(f'{file.name}: уже обработан в этом обследовании.')
                    progress.progress((i + 1) / len(files))
            except Exception as exc:
                st.error(f'Не удалось загрузить модель: {exc}')
    if st.session_state.rows:
        st.subheader('Результаты детекции')
        for name, image, trash, biota in st.session_state.previews[-12:]:
            st.image(image, caption=f'{name} | мусор: {trash}, биообъекты: {biota}', width=450)
        render_dashboard(st, summarize(st.session_state.rows, threshold, min_images))
        st.download_button('Скачать наблюдения', pd.DataFrame(st.session_state.rows).to_csv(index=False).encode('utf-8-sig'),
                           'observations.csv', 'text/csv')
        object_columns = ['site', 'date', 'image', 'label', 'confidence', 'x1', 'y1', 'x2', 'y2']
        st.download_button('Скачать детекции', pd.DataFrame(st.session_state.objects, columns=object_columns).to_csv(index=False).encode('utf-8-sig'),
                           'detections.csv', 'text/csv')
    else:
        st.info('Для проверки ML скачайте примеры командой python download_examples.py или загрузите собственные снимки.')
    st.caption('Детекции не равны численности животных или физической плотности мусора. Сессия временная.')
