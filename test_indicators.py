"""Pruebas unitarias de los cálculos de indicadores técnicos."""

import unittest

import numpy as np
import pandas as pd

from indicators import calculate_indicators, calculate_rsi


class TestTechnicalIndicators(unittest.TestCase):
    def setUp(self):
        self.index = pd.bdate_range("2024-01-01", periods=260)
        self.prices = pd.Series(
            100.0 + np.arange(260, dtype=float), index=self.index, name="TEST"
        )

    def test_sma_values_start_after_required_observations(self):
        result = calculate_indicators(self.prices)

        self.assertTrue(pd.isna(result["sma_50"].iloc[48]))
        self.assertAlmostEqual(result["sma_50"].iloc[49], self.prices.iloc[:50].mean())
        self.assertTrue(pd.isna(result["sma_200"].iloc[198]))
        self.assertAlmostEqual(result["sma_200"].iloc[199], self.prices.iloc[:200].mean())

    def test_rsi_edge_cases(self):
        rising = pd.Series(np.arange(100.0, 130.0))
        falling = pd.Series(np.arange(130.0, 100.0, -1.0))
        flat = pd.Series(np.full(30, 100.0))

        self.assertAlmostEqual(calculate_rsi(rising).iloc[-1], 100.0)
        self.assertAlmostEqual(calculate_rsi(falling).iloc[-1], 0.0)
        self.assertAlmostEqual(calculate_rsi(flat).iloc[-1], 50.0)

    def test_macd_histogram_is_macd_minus_signal(self):
        result = calculate_indicators(self.prices)
        valid = result.dropna(subset=["macd", "macd_signal", "macd_histogram"])

        self.assertFalse(valid.empty)
        np.testing.assert_allclose(
            valid["macd_histogram"].to_numpy(),
            (valid["macd"] - valid["macd_signal"]).to_numpy(),
        )

    def test_volatility_uses_20_log_returns_and_annualization(self):
        result = calculate_indicators(self.prices)
        log_returns = np.log(self.prices / self.prices.shift(1))
        expected = log_returns.rolling(20).std(ddof=1) * np.sqrt(252) * 100

        np.testing.assert_allclose(
            result["volatility_20d_ann_pct"].to_numpy(),
            expected.to_numpy(),
            equal_nan=True,
        )

    def test_short_history_keeps_long_sma_unavailable(self):
        short_prices = self.prices.iloc[:100]
        result = calculate_indicators(short_prices)

        self.assertTrue(result["sma_50"].notna().any())
        self.assertTrue(result["sma_200"].isna().all())


if __name__ == "__main__":
    unittest.main()
