"""Pruebas unitarias del motor de backtesting de estrategias."""

import unittest

import numpy as np
import pandas as pd

from strategy_backtesting import build_sma_positions, simulate_equity_curve


class TestStrategyBacktesting(unittest.TestCase):
    def test_sma_signal_is_delayed_one_session(self):
        prices = pd.Series(
            [10, 9, 8, 7, 8, 9, 10, 11, 12, 13],
            index=pd.bdate_range("2024-01-01", periods=10),
            dtype=float,
        )
        fast = prices.rolling(2, min_periods=2).mean()
        slow = prices.rolling(3, min_periods=3).mean()
        signal_at_close = (fast > slow).where(fast.notna() & slow.notna()).astype(float)
        positions = build_sma_positions(prices, fast_window=2, slow_window=3)

        self.assertTrue(pd.isna(positions.iloc[2]))
        self.assertEqual(positions.iloc[5], signal_at_close.iloc[4])
        self.assertEqual(positions.iloc[6], signal_at_close.iloc[5])

    def test_sma_positions_are_only_long_or_cash(self):
        prices = pd.Series(
            np.linspace(100, 150, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        positions = build_sma_positions(prices, fast_window=20, slow_window=50).dropna()
        self.assertFalse(positions.empty)
        self.assertTrue(set(positions.unique()).issubset({0.0, 1.0}))

    def test_commissions_are_charged_on_entry_and_exit(self):
        index = pd.bdate_range("2024-01-01", periods=3)
        close = pd.Series([100.0, 110.0, 100.0], index=index)
        positions = pd.Series([1.0, 1.0, 0.0], index=index)

        curve, metrics = simulate_equity_curve(
            close, positions, capital_usd=100.0, fee_usd_one_way=1.0
        )

        self.assertAlmostEqual(curve["equity_usd"].iloc[0], 99.0)
        self.assertAlmostEqual(curve["equity_usd"].iloc[1], 108.9)
        self.assertAlmostEqual(curve["equity_usd"].iloc[2], 98.0)
        self.assertEqual(metrics["transacciones"], 2)
        self.assertAlmostEqual(metrics["comisiones_totales_usd"], 2.0)

    def test_open_position_is_liquidated_at_end(self):
        index = pd.bdate_range("2024-01-01", periods=3)
        close = pd.Series([100.0, 110.0, 121.0], index=index)
        positions = pd.Series([1.0, 1.0, 1.0], index=index)

        curve, metrics = simulate_equity_curve(
            close, positions, capital_usd=100.0, fee_usd_one_way=1.0
        )

        self.assertAlmostEqual(curve["equity_usd"].iloc[-1], 118.79)
        self.assertEqual(metrics["transacciones"], 2)
        self.assertEqual(metrics["operaciones_completas"], 1)

    def test_rejects_fast_window_not_smaller_than_slow(self):
        prices = pd.Series([10.0, 11.0, 12.0])
        with self.assertRaises(ValueError):
            build_sma_positions(prices, fast_window=20, slow_window=10)


if __name__ == "__main__":
    unittest.main()
