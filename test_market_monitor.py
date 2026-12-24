import unittest

import numpy as np
import pandas as pd

from market_monitor import evaluate


class MonitorTests(unittest.TestCase):
    def test_risk_profile_and_missing_news(self):
        p = pd.Series(100 * np.exp(np.arange(100) * .001 + .02 * np.sin(np.arange(100))),
                      index=pd.bdate_range("2020-01-01", periods=100))
        safe = evaluate(p, [], None, "conservador")
        risky = evaluate(p, [], None, "agresivo")
        self.assertLess(safe["puntuacion"], risky["puntuacion"])
        self.assertTrue(np.isnan(safe["sentimiento"]))
        positive = evaluate(p, [{"sentimiento": .8}], 120, "moderado")
        negative = evaluate(p, [{"sentimiento": -.8}], 120, "moderado")
        self.assertGreater(positive["puntuacion"], negative["puntuacion"])

    def test_short_history(self):
        with self.assertRaises(ValueError):
            evaluate(pd.Series([1, 2]), [], None, "moderado")


if __name__ == "__main__":
    unittest.main()
