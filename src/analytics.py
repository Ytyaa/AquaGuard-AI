"""Агрегация наблюдений, динамика и прозрачные правила приоритизации."""
import pandas as pd

COLUMNS = ['site', 'date', 'image', 'trash', 'biota']


def summarize(rows, threshold=2.0, min_images=3):
    """Группирует снимки по участку и дате. Индекс = мусор на снимок."""
    df = pd.DataFrame(rows, columns=COLUMNS).copy()
    if df.empty:
        return pd.DataFrame(columns=['site', 'date', 'images', 'trash', 'biota',
                                    'trash_per_image', 'change', 'priority'])
    df['date'] = pd.to_datetime(df['date'], errors='raise').dt.date
    if df[['site', 'date', 'image']].isna().any().any():
        raise ValueError('Участок, дата и имя снимка обязательны')
    if df.duplicated(['site', 'date', 'image']).any():
        raise ValueError('Повторяющийся снимок в одном обследовании')
    for col in ['trash', 'biota']:
        df[col] = pd.to_numeric(df[col], errors='raise')
        if df[col].isna().any() or (df[col] < 0).any() or (df[col] % 1 != 0).any():
            raise ValueError('Количество объектов должно быть целым и неотрицательным')
    summary = (df.groupby(['site', 'date'], as_index=False)
               .agg(images=('image', 'size'), trash=('trash', 'sum'), biota=('biota', 'sum'))
               .sort_values(['site', 'date']).reset_index(drop=True))
    summary['trash_per_image'] = summary['trash'] / summary['images']
    # Изменение относительно предыдущего обследования того же участка.
    summary['change'] = summary.groupby('site')['trash_per_image'].diff()
    summary['priority'] = 'Обычный'
    summary.loc[summary['trash_per_image'] >= threshold, 'priority'] = 'Высокий'
    summary.loc[summary['images'] < min_images, 'priority'] = 'Мало данных'
    return summary


def latest_priority(summary):
    """Последнее обследование каждого участка, сортировка по индексу."""
    if summary.empty:
        return summary.copy()
    latest = summary.sort_values('date').groupby('site', as_index=False).tail(1).copy()
    latest['rank'] = latest['priority'].map({'Высокий': 0, 'Обычный': 1, 'Мало данных': 2})
    return latest.sort_values(['rank', 'trash_per_image'], ascending=[True, False]).drop(columns='rank')
