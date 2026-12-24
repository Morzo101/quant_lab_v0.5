"""Pruebas deterministas del análisis completo sin conexión."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import quantitative_engines as e
from complete_analysis import load_data, run
from quantitative_config import merge_config


def sample(n=320):
    rng = np.random.default_rng(7)
    index = pd.bdate_range("2020-01-01", periods=n, name="Date")
    a = 100 * np.exp(np.cumsum(rng.normal(.0006, .012, n)))
    b = 80 * np.exp(np.cumsum(rng.normal(.0003, .009, n)))
    return {t: pd.DataFrame({"Close": p, "High": p * 1.01, "Low": p * .99,
                             "Volume": np.full(n, 1000)}, index=index)
            for t, p in (("AAA", a), ("BBB", b))}


class QuantitativeTests(unittest.TestCase):
    def setUp(self):
        self.c = merge_config({"data": {"tickers": ["AAA", "BBB"]}})
        self.data = sample()
        self.prices = pd.DataFrame({t: f.Close for t, f in self.data.items()})

    def test_config_validation(self):
        for override in (
            {"unknown": 1}, {"backtest": {"fast": 60}},
            {"fundamental": {"dcf": {"wacc": .02}}},
            {"monte_carlo": {"weights": [.8, .8]}},
            {"data": {"start": "2024-01-02", "end": "2024-01-01"}},
            {"technical": {"sma": [0]}}, {"modules": ["missing"]},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                merge_config(override)

    def test_technical_is_causal_and_uses_ohlcv(self):
        full = e.technical(self.data["AAA"], self.c["technical"], 252)
        prefix = e.technical(self.data["AAA"].iloc[:150], self.c["technical"], 252)
        pd.testing.assert_frame_equal(full.iloc[:150], prefix)
        self.assertIn("atr", full)
        self.assertIn("volume_mean", full)
        self.assertTrue(pd.isna(full["sma_200"].iloc[198]))

    def test_historical_drawdown_includes_initial_peak(self):
        prices = pd.DataFrame({"A": [100., 80., 90., 100.]},
                              index=pd.bdate_range("2024-01-01", periods=4))
        row = e.historical(prices, self.c["historical"])["resumen"].iloc[0]
        self.assertAlmostEqual(row.max_drawdown, -.2)
        self.assertEqual(row.sesiones_recuperacion, 2)

    def test_backtest_costs_and_execution_lag(self):
        index = pd.bdate_range("2024-01-01", periods=4)
        prices = pd.Series([100., 110., 121., 133.1], index=index)
        c = {**self.c["backtest"], "capital": 100., "fee": 1., "slippage_bps": 0.}
        curve, m = e.simulate_strategy(prices, pd.Series(1., index=index), c)
        self.assertEqual(curve.index[0], index[1])
        self.assertAlmostEqual(curve.equity.iloc[0], 99)
        self.assertAlmostEqual(curve.equity.iloc[-1], 118.79)
        self.assertEqual(m["transacciones"], 2)

    def test_monte_carlo_reproducibility_and_portfolio(self):
        c = {**self.c["monte_carlo"], "models": ["gbm", "bootstrap", "student_t"],
             "simulations": 200, "horizons": [5], "weights": [1., 0.]}
        a = e.monte_carlo(self.prices, c)
        pd.testing.assert_frame_equal(a, e.monte_carlo(self.prices, c))
        for model in c["models"]:
            rows = a[a.modelo == model].set_index("activo")
            self.assertAlmostEqual(rows.loc["AAA", "retorno_mediano"], rows.loc["CARTERA", "retorno_mediano"])
            self.assertTrue(0 <= rows.loc["AAA", "probabilidad_perdida"] <= 1)

    def test_stop_executes_next_close_and_respects_exposure(self):
        index = pd.bdate_range("2024-01-01", periods=6)
        p = pd.Series([100., 100., 80., 70., 75., 80.], index=index)
        c = {**self.c["backtest"], "capital": 100., "fee": 0., "slippage_bps": 0.,
             "exposure": .5, "stop_loss": .1}
        curve, _ = e.simulate_strategy(p, pd.Series(1., index=index), c, execution_lag=0)
        self.assertEqual(list(curve.position), [1, 1, 1, 0, 0, 0])
        self.assertAlmostEqual(curve.equity.iloc[-1], 85.)

    def test_portfolio_constraints(self):
        c = {**self.c["portfolio"], "min_weight": .2, "max_weight": .8}
        result = e.portfolio(self.prices, c, 252)
        w = result["pesos"]["objetivo"]
        self.assertAlmostEqual(w.sum(), 1)
        self.assertTrue(((w >= .2 - 1e-8) & (w <= .8 + 1e-8)).all())
        self.assertAlmostEqual(result["recomendacion"]["importe"].sum(), c["capital"])
        self.assertAlmostEqual(result["recomendacion"]["porcentaje"].sum(), 100)
        self.assertIn("indice_diversificacion", result["metricas"])
        with self.assertRaises(ValueError):
            e.portfolio(self.prices, {**c, "max_weight": .4}, 252)

    def test_dcf_and_missing_data(self):
        c = self.c["fundamental"]
        asset = {"free_cash_flow": 100., "net_debt": 50., "shares": 10., "price": 20., "eps": 2.}
        result = e.fundamental({"AAA": asset}, c, ["AAA", "BBB"]).set_index("ticker")
        d = c["dcf"]
        expected = (sum(100 * 1.05**t / 1.1**t for t in range(1, 6)) +
                    100 * 1.05**5 * 1.02 / (.1 - .02) / 1.1**5 - 50) / 10
        self.assertAlmostEqual(result.loc["AAA", "dcf_por_accion"], expected)
        self.assertEqual(result.loc["AAA", "per"], 10)
        self.assertEqual(result.loc["BBB", "estado"], "sin datos fundamentales")

    def test_strategies_and_walk_forward(self):
        p = self.prices.AAA
        for strategy in self.c["backtest"]["strategies"] + [
            "rsi", "macd", "momentum", "mean_reversion", "breakout", "combined"]:
            sig = e.strategy_signal(p, strategy, self.c["backtest"])
            prefix = e.strategy_signal(p.iloc[:160], strategy, self.c["backtest"])
            pd.testing.assert_series_equal(sig.iloc[:160], prefix)
            curve, _ = e.simulate_strategy(p, sig, self.c["backtest"])
            self.assertTrue((curve.equity > 0).all())
        result = e.walk_forward(p, {"train": 120, "test": 40, "fast_windows": [3, 5],
                                    "slow_windows": [10, 20]}, self.c["backtest"], 252)
        self.assertEqual(len(result), 5)

    def test_offline_end_to_end_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for ticker, frame in self.data.items():
                frame.to_csv(root / f"{ticker}.csv")
            config = merge_config({
                "data": {"source": "csv", "path": str(root), "tickers": ["AAA", "BBB"], "period": "max"},
                "modules": ["historical", "technical", "fundamental", "backtest", "monte_carlo", "portfolio", "advanced"],
                "fundamental": {"assets": {"AAA": {"price": 100}, "BBB": {"price": 80}}},
                "monte_carlo": {"simulations": 100, "horizons": [5]},
                "advanced": {"train": 120, "test": 40, "fast_windows": [3], "slow_windows": [10]},
                "output": str(root / "out"),
            })
            folder = run(config)
            status = json.loads((folder / "status.json").read_text())
            self.assertEqual(set(status.values()), {"completado"})
            self.assertTrue((folder / "report.html").exists())
            self.assertTrue((folder / "portfolio_frontera.csv").exists())
            replay = {**config, "data": {**config["data"], "path": str(folder / "data")}}
            actual = load_data(replay)["AAA"]
            pd.testing.assert_frame_equal(actual, self.data["AAA"][actual.columns], check_freq=False)

    def test_fundamental_only_needs_no_market_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = merge_config({"modules": ["fundamental"], "data": {"tickers": ["AAA"]},
                                   "fundamental": {"assets": {"AAA": {"price": 10, "eps": 2}}},
                                   "output": tmp})
            folder = run(config)
            self.assertEqual(json.loads((folder / "status.json").read_text())["fundamental"], "completado")


if __name__ == "__main__":
    unittest.main()
