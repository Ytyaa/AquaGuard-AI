import unittest
import pandas as pd
from src.analytics import summarize, latest_priority
from src.alerts import make_alerts
from src.detector import count_objects


def row(site, day, image, trash, biota=0):
    return dict(site=site, date=day, image=image, trash=trash, biota=biota)


class AnalyticsTests(unittest.TestCase):
    def test_normalization_and_zero_images(self):
        rows = [row('A', '2026-12-01', '1', 4), row('A', '2026-12-01', '2', 0)]
        result = summarize(rows, min_images=2).iloc[0]
        self.assertEqual(result.trash_per_image, 2)
        self.assertEqual(result.priority, 'Высокий')
        self.assertEqual(result.images, 2)

    def test_insufficient_data(self):
        result = summarize([row('A', '2026-12-01', '1', 9)])
        self.assertEqual(result.iloc[0].priority, 'Мало данных')
        self.assertIn('дополнительные данные', make_alerts(result)[0])

    def test_change_is_per_site(self):
        rows = [row('A', '2026-12-02', '2', 5), row('B', '2026-12-01', '1', 7),
                row('A', '2026-12-01', '1', 2)]
        result = summarize(rows, min_images=1)
        self.assertEqual(result[result.site == 'A'].iloc[-1].change, 3)
        self.assertTrue(pd.isna(result[result.site == 'B'].iloc[0].change))

    def test_priority_latest(self):
        rows = [row('A', '2026-12-01', '1', 10), row('A', '2026-12-02', '2', 0),
                row('B', '2026-12-02', '1', 3)]
        result = latest_priority(summarize(rows, min_images=1))
        self.assertEqual(result.site.tolist(), ['B', 'A'])
        self.assertEqual(len(make_alerts(result)), 1)

    def test_duplicate_and_invalid_values(self):
        r = row('A', '2026-12-01', '1', 1)
        with self.assertRaises(ValueError):
            summarize([r, r])
        for bad in [-1, 0.5, None]:
            with self.assertRaises(ValueError):
                summarize([dict(r, trash=bad)])

    def test_empty(self):
        self.assertTrue(summarize([]).empty)
        self.assertEqual(make_alerts(latest_priority(summarize([]))), [])

    def test_classes(self):
        objects = [{'label': x} for x in ['trash', 'fish', 'plant', 'rov', 'trash', 'other']]
        self.assertEqual(count_objects(objects), (2, 2))

if __name__ == '__main__':
    unittest.main()
