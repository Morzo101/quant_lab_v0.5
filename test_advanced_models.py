"""Pruebas de modelos avanzados, alineación temporal y validación."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import advanced_models as a
from complete_analysis import run, select_window
from quantitative_config import merge_config
from fundamental_data import extract_yahoo, yahoo_fundamentals


def prices(n=360):
    rng = np.random.default_rng(16)
    variance = np.empty(n)
    returns = np.empty(n)
    variance[0] = .0001
    for i in range(n):
        if i:
            variance[i] = .000005 + .12 * returns[i - 1]**2 + .83 * variance[i - 1]
        returns[i] = rng.normal(0, np.sqrt(variance[i]))
    index = pd.bdate_range("2020-01-01", periods=n, name="Date")
    return pd.DataFrame({"AAA": 100 * np.cumprod(1 + returns),
                         "BBB": 80 * np.cumprod(1 + .6 * returns + rng.normal(0, .006, n))},
                        index=index)


class AdvancedTests(unittest.TestCase):
    def setUp(self):
        self.p = prices()
        self.c = merge_config({"data": {"tickers": ["AAA", "BBB"]}})

    def test_factor_csv_and_chronological_regression(self):
        rng = np.random.default_rng(2)
        index = self.p.index[1:]
        mkt = rng.normal(0, .01, len(index))
        size = rng.normal(0, .008, len(index))
        rf = np.full(len(index), .0001)
        ret = rf + .0002 + 1.4 * mkt - .5 * size + rng.normal(0, .00001, len(index))
        p = pd.DataFrame({"AAA": 100 * np.r_[1, np.cumprod(1 + ret)]}, index=self.p.index)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "factors.csv"
            pd.DataFrame({"MKT": mkt, "SMB": size, "RF": rf}, index=index).to_csv(path)
            cfg = {**self.c["factor"], "source": "csv", "path": str(path),
                   "columns": ["MKT", "SMB"], "risk_free_column": "RF"}
            result = a.factor_models(p, cfg, 252)
            coef = result["AAA_coeficientes"].coeficiente
            self.assertAlmostEqual(coef["MKT"], 1.4, places=2)
            self.assertAlmostEqual(coef["SMB"], -.5, places=2)
            self.assertLess(result["AAA_coeficientes"].loc["MKT", "error_hac"], .01)
            self.assertLess(result["AAA_metricas"].rmse_test.iloc[0], .001)
        lag = a.lagged_regressions(self.p, {**self.c["regression"], "market_ticker": "AAA"})
        self.assertIn("market_lag_1", lag["BBB_coeficientes"].index)
        self.assertNotIn("market_lag_1", lag["AAA_coeficientes"].index)

    def test_garch_and_volatility_out_of_sample(self):
        g = {**self.c["garch"], "horizon": 4, "distribution": "t"}
        result = a.garch_analysis(self.p[["AAA"]], g, 252)
        self.assertEqual(len(result["AAA_prediccion"]), 4)
        self.assertTrue((result["AAA_prediccion"].varianza > 0).all())
        egarch = {**g, "variant": "egarch", "o": 1, "simulation_paths": 200}
        first = a.garch_analysis(self.p[["AAA"]], egarch, 252)
        second = a.garch_analysis(self.p[["AAA"]], egarch, 252)
        pd.testing.assert_frame_equal(first["AAA_prediccion"], second["AAA_prediccion"])
        cfg = {**self.c["volatility_forecast"], "train": 220, "test": 8, "refit": 4}
        for model in ("garch", "ewma", "historical"):
            first = a.volatility_forecast(self.p[["AAA"]], {**cfg, "model": model}, g, 252)
            changed = self.p[["AAA"]].copy()
            changed.iloc[-2:] *= 1.5
            second = a.volatility_forecast(changed, {**cfg, "model": model}, g, 252)
            np.testing.assert_allclose(first["AAA_predicciones"].segundo_momento.iloc[:-1],
                                       second["AAA_predicciones"].segundo_momento.iloc[:-1])
            self.assertEqual(len(first["AAA_predicciones"]), 8)

    def test_ml_models_purge_and_future_invariance(self):
        for model, grid in (("ridge", [.1, 1.]), ("random_forest", [2, 4]),
                            ("hist_gradient_boosting", [2, 4])):
            with self.subTest(model=model):
                cfg = {**self.c["machine_learning"], "model": model, "search_values": grid,
                       "train": 100, "test": 80, "horizon": 5, "lags": 5, "trees": 5}
                first = a.machine_learning(self.p[["AAA"]], cfg, 252)
                folds = first["AAA_tramos"]
                self.assertTrue((pd.to_datetime(folds.fin_etiquetas_train) <=
                                 pd.to_datetime(folds.inicio_test)).all())
                changed = self.p[["AAA"]].copy()
                changed.iloc[250:] *= np.linspace(1, 2, len(changed) - 250)[:, None]
                second = a.machine_learning(changed, cfg, 252)
                before = first["AAA_predicciones"].loc[:self.p.index[249], "estimado"]
                after = second["AAA_predicciones"].loc[before.index, "estimado"]
                np.testing.assert_allclose(before, after)
                self.assertTrue(np.isfinite(first["AAA_metricas"].rmse.iloc[0]))

    def test_cscv_and_window(self):
        cfg = {**self.c["validation"], "blocks": 6, "max_splits": 20,
               "fast_windows": [3, 5], "slow_windows": [10, 20]}
        result = a.overfitting_validation(self.p[["AAA"]], cfg, self.c["backtest"], 252)
        self.assertEqual(len(result["AAA_particiones"]), 20)
        self.assertTrue(0 <= result["AAA_resumen"].pbo.iloc[0] <= 1)
        selected = select_window(self.p, {"start": None, "end": str(self.p.index[200].date()), "lookback": 50})
        self.assertEqual(len(selected), 50)
        self.assertEqual(selected.index[-1], self.p.index[200])

    def test_fundamental_source_currency_and_overrides(self):
        income = pd.DataFrame({2025: [5., 100., 25., 20., 100.],
                               2024: [4., 90., 20., 16., 90.]},
                              index=["Diluted EPS", "Total Revenue", "Operating Income",
                                     "Tax Provision", "Pretax Income"])
        balance = pd.DataFrame({2025: [100., 30., 10.]},
                               index=["Stockholders Equity", "Total Debt", "Cash And Cash Equivalents"])
        info = {"currency": "USD", "financialCurrency": "USD", "currentPrice": 25.,
                "sharesOutstanding": 10., "freeCashflow": 12.}
        cashflow = pd.DataFrame({2025: [7., -4., -2.]},
                                index=["Depreciation And Amortization", "Capital Expenditure",
                                       "Change In Working Capital"])
        fields, meta = extract_yahoo(info, income, balance, cashflow)
        self.assertAlmostEqual(fields["eps_growth"], .25)
        self.assertAlmostEqual(fields["nopat"], 20.)
        self.assertAlmostEqual(fields["invested_capital"], 120.)
        self.assertEqual(fields["free_cash_flow"], 21.)
        self.assertNotEqual(meta["metodo_fcff"], "No disponible")
        incomplete, _ = extract_yahoo(info, income, balance)
        self.assertNotIn("free_cash_flow", incomplete)
        self.assertEqual(fields["reported_free_cash_flow"], 12.)
        mismatch, _ = extract_yahoo({**info, "financialCurrency": "EUR"}, income, balance)
        self.assertNotIn("eps", mismatch)
        self.assertNotIn("revenue", mismatch)

        class Fake:
            income_stmt = income
            balance_sheet = balance
            cashflow = pd.DataFrame()
            def get_info(self):
                return info

        def factory(ticker):
            if ticker == "FAIL":
                raise ValueError("sin datos")
            return Fake()

        assets, sources = yahoo_fundamentals(["AAA", "FAIL"], {"AAA": {"free_cash_flow": 14.}}, factory)
        self.assertEqual(assets["AAA"]["free_cash_flow"], 14.)
        self.assertNotIn("FAIL", assets)
        self.assertEqual(sources.loc[1, "error"], "sin datos")

    def test_fundamental_only_and_backtest_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.p[["AAA"]].rename(columns={"AAA": "Close"}).to_csv(root / "AAA.csv")
            cfg = merge_config({"data": {"source": "csv", "path": str(root), "period": "max",
                                         "tickers": ["AAA"]},
                                "modules": ["fundamental", "backtest"],
                                "fundamental": {"assets": {"AAA": {"eps": 2}}},
                                "backtest": {"window": {"lookback": 80}, "strategies": ["buy_hold"]},
                                "output": str(root / "out")})
            folder = run(cfg)
            table = pd.read_csv(folder / "backtest_AAA_buy_hold.csv")
            self.assertEqual(len(table), 80)
            fund = pd.read_csv(folder / "fundamental_resumen.csv")
            self.assertAlmostEqual(fund.per.iloc[0], self.p.AAA.iloc[-1] / 2)
            cfg["modules"] = ["fundamental"]
            with patch("fundamental_data.yahoo_fundamentals", return_value=(
                    {"AAA": {"price": 20., "eps": 2.}}, pd.DataFrame([{"ticker": "AAA"}]))):
                cfg["fundamental"]["source"] = "yahoo"
                folder = run(cfg)
                self.assertEqual(pd.read_csv(folder / "fundamental_resumen.csv").per.iloc[0], 10.)
            replay = json.loads((folder / "replay.json").read_text())
            repeated = run(replay)
            self.assertEqual(pd.read_csv(repeated / "fundamental_resumen.csv").per.iloc[0], 10.)

    def test_all_modules_and_failure_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for ticker in self.p:
                self.p[[ticker]].rename(columns={ticker: "Close"}).to_csv(root / f"{ticker}.csv")
            cfg = merge_config({"data": {"source": "csv", "path": str(root), "period": "max",
                                         "tickers": ["AAA", "BBB"]},
                                "modules": ["historical", "factor", "regression", "garch",
                                            "machine_learning", "volatility_forecast", "validation"],
                                "machine_learning": {"train": 100, "test": 100, "trees": 5},
                                "volatility_forecast": {"train": 180, "test": 4, "refit": 2},
                                "validation": {"fast_windows": [3, 5], "slow_windows": [10, 20]},
                                "output": str(root / "out")})
            folder = run(cfg)
            status = json.loads((folder / "status.json").read_text())
            self.assertEqual(set(status.values()), {"completado"})
            self.assertTrue((folder / "machine_learning_AAA_predicciones.csv").exists())
            cfg["factor"].update(source="csv", path=str(root / "missing.csv"))
            folder = run(cfg)
            status = json.loads((folder / "status.json").read_text())
            self.assertTrue(status["factor"].startswith("error:"))
            self.assertEqual(status["historical"], "completado")


if __name__ == "__main__":
    unittest.main()
