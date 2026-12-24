import unittest

import numpy as np
import pandas as pd

from quantitative_config import default_config
from strategy_lab import evaluate_lab


class LabTests(unittest.TestCase):
    def test_temporal_folds_and_future_independence(self):
        dates = pd.bdate_range("2020-01-01", periods=220)
        p = pd.Series(100 * np.exp(.001 * np.arange(220) + .04 * np.sin(np.arange(220) / 5)),
                      index=dates)
        c = default_config()["backtest"]
        c["strategies"] = ["buy_hold", "sma", "rsi"]
        c.update(fast=3, slow=8, rsi_period=5)
        windows = {"train": 60, "test": 20}
        first = evaluate_lab(p, c, windows)
        changed = p.copy()
        changed.iloc[100:] *= np.linspace(1, 2, 120)
        second = evaluate_lab(changed, c, windows)
        self.assertEqual(first["tramos"].iloc[0]["ganador"], second["tramos"].iloc[0]["ganador"])
        self.assertEqual(len(first["candidatos"]), 3)
        self.assertTrue(first["equity"].index.is_unique)
        self.assertIn("brecha_sharpe_train_test", first["candidatos"])

    def test_insufficient_history(self):
        p = pd.Series(range(1, 20), index=pd.bdate_range("2020-01-01", periods=19))
        with self.assertRaises(ValueError):
            evaluate_lab(p, default_config()["backtest"], {"train": 60, "test": 20})


if __name__ == "__main__":
    unittest.main()
