"""Pruebas de informes individuales y comparaciones."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from comparison_reports import add_study_summaries, pair_metrics, write_comparison_reports
from complete_analysis import run
from quantitative_config import default_config


def sample(tickers):
    dates = pd.bdate_range("2020-01-01", periods=100)
    x = np.arange(len(dates))
    return {t: pd.DataFrame({"Close": 100 * np.exp(.001 * (i + 1) * x +
                             .02 * np.sin(x / (3 + i)))}, index=dates)
            for i, t in enumerate(tickers)}


class ComparisonTests(unittest.TestCase):
    def test_pair_statistics(self):
        dates = pd.bdate_range("2020-01-01", periods=5)
        p = pd.DataFrame({"A": [100, 110, 99, 120, 132],
                          "B": [200, 220, 198, 240, 264]}, index=dates)
        common, result = pair_metrics(p, "A", "B", 252)
        self.assertEqual(len(common), 5)
        self.assertAlmostEqual(result["correlacion"], 1)
        self.assertAlmostEqual(result["beta_1_sobre_2"], 1)
        self.assertAlmostEqual(result["retorno_relativo_1_sobre_2"], 0)
        _, missing = pair_metrics(p.iloc[:2], "A", "B", 252)
        self.assertNotIn("correlacion", missing)

    def test_reports_and_study_updates(self):
        tickers = ["A", "A_B", "C"]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            config = default_config()
            config["data"]["tickers"] = tickers
            write_comparison_reports(folder, sample(tickers),
                                     {"fundamental_resumen": pd.DataFrame(
                                         {"ticker": tickers, "estado": ["ok"] * 3})}, config)
            self.assertEqual(len(list((folder / "tickers").glob("*.html"))), 3)
            self.assertEqual(len(list((folder / "pairs").glob("*.html"))), 3)
            self.assertEqual(len(pd.read_csv(folder / "pair_metrics.csv")), 3)
            self.assertIn("A frente a C", (folder / "comparison.html").read_text())
            self.assertIn("../comparison.html", (folder / "tickers/001_A.html").read_text())
            records = [{"index": 1, "module": "technical", "tables": {
                "A_B": {"data": [{"close": 12}]}}}]
            add_study_summaries(folder, records, tickers)
            add_study_summaries(folder, records, tickers)
            self.assertEqual((folder / "tickers/002_A_B.html").read_text().count("Estudios de profundidad"), 1)
            self.assertIn("close", (folder / "tickers/002_A_B.html").read_text())
            self.assertNotIn("close", (folder / "tickers/001_A.html").read_text())

    def test_many_and_no_prices(self):
        config = default_config()
        config["data"]["tickers"] = ["A", "B", "C", "D", "E", "F"]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_comparison_reports(folder, {}, {}, config)
            self.assertEqual(len(list((folder / "pairs").glob("*.html"))), 15)
            self.assertIn("Se recomienda comparar", (folder / "comparison.html").read_text())

    def test_run_integration(self):
        config = default_config()
        config["data"]["tickers"] = ["A", "B"]
        config["modules"] = ["historical", "technical"]
        with tempfile.TemporaryDirectory() as tmp:
            config["output"] = tmp
            folder = run(config, sample(["A", "B"]))
            self.assertIn("comparison.html", (folder / "report.html").read_text())
            self.assertIn("technical_A", (folder / "tickers/001_A.html").read_text())
            self.assertTrue((folder / "pairs/001_A__002_B.html").exists())


if __name__ == "__main__":
    unittest.main()
