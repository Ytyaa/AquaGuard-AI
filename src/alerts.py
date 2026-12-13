"""Формирование предупреждений для эколога, без внешней рассылки."""


def make_alerts(latest):
    alerts = []
    for row in latest.itertuples(index=False):
        if row.priority == 'Высокий':
            alerts.append(f'{row.site}: {row.trash_per_image:.2f} объекта мусора на снимок. '
                          'Рекомендуется дополнительное обследование.')
        elif row.priority == 'Мало данных':
            alerts.append(f'{row.site}: только {row.images} снимков. Нужны дополнительные данные.')
    return alerts
