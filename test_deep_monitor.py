import unittest

import pandas as pd

from deep_monitor import interpret


class DeepRankingTests(unittest.TestCase):
    def test_risk_and_missing_predictions(self):
        frame = pd.DataFrame([
            dict(ticker="A", volatilidad_anual=.1, drawdown=-.1, sentimiento=0,
                 vol_garch=.1, retorno_modelo_21=.04, ml_rmse=.02,
                 ml_rmse_referencia=.03, pbo=.1, sharpe_walk_forward=1, modelos_completados=8),
            dict(ticker="B", volatilidad_anual=.4, drawdown=-.5, sentimiento=0,
                 modelos_completados=5)])
        result = interpret(frame, "conservador").set_index("ticker")
        self.assertLess(result.loc["A", "riesgo_relativo"], result.loc["B", "riesgo_relativo"])
        self.assertTrue(pd.isna(result.loc["B", "potencial_21"]))


if __name__ == "__main__":
    unittest.main()
