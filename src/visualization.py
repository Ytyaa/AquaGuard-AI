"""Отображение агрегированных данных и экспорт в CSV."""
from src.analytics import latest_priority
from src.alerts import make_alerts


def render_dashboard(st, summary):
    if summary.empty:
        st.info('Нет обработанных обследований.')
        return
    latest = latest_priority(summary)
    a, b, c = st.columns(3)
    a.metric('Обработано снимков', int(summary['images'].sum()))
    b.metric('Детекций мусора', int(summary['trash'].sum()))
    c.metric('Биообъектов (детекций)', int(summary['biota'].sum()))
    st.subheader('Динамика по участкам')
    chart = summary.pivot(index='date', columns='site', values='trash_per_image')
    st.line_chart(chart)
    st.subheader('Очередь обследования')
    st.dataframe(latest, hide_index=True)
    for message in make_alerts(latest):
        st.warning(message)
    st.download_button('Скачать отчёт CSV', summary.to_csv(index=False).encode('utf-8-sig'),
                       'report.csv', 'text/csv')
