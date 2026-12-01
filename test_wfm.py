import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from erlang import agents_required, erlang_c, service_level, with_shrinkage
from forecast import forecast_day, load_gold, wape


class ErlangTest(unittest.TestCase):
    def test_known_value(self):
        # 1 Erlang com 2 agentes: P(espera) = 1/3 (cálculo fechado)
        self.assertAlmostEqual(erlang_c(1.0, 2), 1 / 3)

    def test_unstable_queue(self):
        self.assertEqual(erlang_c(10, 10), 1.0)
        self.assertEqual(service_level(10, 9, 240, 20), 0.0)

    def test_required_meets_sla_and_is_minimal(self):
        calls, aht = 120, 240
        n = agents_required(calls, aht, max_occupancy=1.0)
        a = calls * aht / 1800
        self.assertGreaterEqual(service_level(a, n, aht, 20), 0.80)
        self.assertLess(service_level(a, n - 1, aht, 20), 0.80)

    def test_shrinkage(self):
        self.assertEqual(with_shrinkage(7, 0.30), 10)


class ForecastTest(unittest.TestCase):
    def setUp(self):
        # 5 semanas; volume do intervalo 10:00 cresce 10 por semana, TMA fixo em 100 s
        rows = []
        for d in pd.date_range("1999-01-03", periods=35):
            week = (d - pd.Timestamp("1999-01-03")).days // 7
            rows.append({"interval_start": d + pd.Timedelta("10:00:00"), "offered": 100 + 10 * week,
                         "answered": 90, "abandoned": 10, "service_level": 0.8, "aht_s": 100.0,
                         "asa_s": 5.0, "agents_active": 10})
        self.path = os.path.join(tempfile.mkdtemp(), "gold.csv")
        pd.DataFrame(rows).to_csv(self.path, index=False)

    def test_load_gold_fills_grid(self):
        g = load_gold(self.path)
        self.assertEqual(len(g), 35 * 48)
        self.assertEqual(g.offered.sum(), sum(100 + 10 * (i // 7) for i in range(35)))

    def test_forecast_weights_recent_weeks(self):
        g = load_gold(self.path)
        fc = forecast_day(g, pd.Timestamp("1999-02-03")).set_index("slot")
        # semanas anteriores: 130,120,110,100 com pesos 4,3,2,1 -> 120
        self.assertAlmostEqual(fc.loc[20, "forecast"], 120.0)
        self.assertAlmostEqual(fc.loc[20, "aht_forecast"], 100.0)
        self.assertTrue(np.isnan(fc.loc[0, "aht_forecast"]))  # sem volume, sem TMA

    def test_wape(self):
        self.assertEqual(wape([1.0, 2.0], [1.0, 2.0]), 0.0)
        self.assertAlmostEqual(wape([10, 10], [5, 15]), 0.5)


if __name__ == "__main__":
    unittest.main()
