"""Análisis cuantitativo periódico de un universo de acciones."""
import numpy as np
import pandas as pd

import advanced_models as models
import quantitative_engines as engines
from quantitative_config import default_config
from strategy_lab import evaluate_lab


def analyze_asset(ticker, prices, benchmark=None):
    """Cada modelo conserva sus errores para evitar presentar resultados ausentes como válidos."""
    p = prices.dropna()
    if len(p) < 300:
        raise ValueError("Se necesitan al menos 300 sesiones para el análisis profundo.")
    c = default_config("research")
    c["backtest"]["strategies"] = ["buy_hold", "sma", "rsi", "macd", "momentum", "mean_reversion", "breakout"]
    c["advanced"].update(train=252, test=63)
    c["machine_learning"].update(target="return", horizon=21, train=252, test=63,
                                  search_values=[0.1, 1, 10])
    c["validation"].update(fast_windows=[5, 10, 20], slow_windows=[40, 60, 100], max_splits=30)
    r = p.pct_change(fill_method=None).dropna()
    row = {"retorno_anual": (p.iloc[-1] / p.iloc[0]) ** (252 / len(r)) - 1,
           "drawdown": (p / p.cummax() - 1).min()}
    errors = {}
    def technical():
        latest = engines.technical(p.to_frame("Close"), c["technical"], 252).iloc[-1]
        row["rsi"] = float(latest["rsi_" + str(c["technical"]["rsi_period"])])
        row["macd_hist"] = float(latest["macd_hist"])
        row["regimen"] = str(latest["regimen"])
    def task(name, fn):
        try:
            fn()
        except Exception as exc:
            errors[name] = str(exc)
    def garch():
        _, fit = models.fit_garch(r, c["garch"])
        row["vol_garch"] = float(np.sqrt(fit.forecast(horizon=1).variance.iloc[-1, 0] * 252) / 100)
    def ml():
        result = models.machine_learning(p.to_frame(ticker), c["machine_learning"], 252)
        m = result[ticker + "_metricas"].iloc[0]
        row.update(ml_rmse=m.rmse, ml_rmse_referencia=m.rmse_referencia, ml_r2=m.r2)
        # Predicción a 21 sesiones desde las características del último cierre.
        x, y, _ = models.supervised_features(p, c["machine_learning"], 252)
        last = {f"ret_{lag}": r.iloc[-1 - lag] for lag in range(c["machine_learning"]["lags"])}
        last.update(media=r.tail(c["machine_learning"]["lags"]).mean(),
                    volatilidad=r.tail(c["machine_learning"]["lags"]).std(),
                    momentum=p.iloc[-1] / p.iloc[-1-c["machine_learning"]["lags"]] - 1)
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            model = models.make_estimator(c["machine_learning"], 1.0)
            model.fit(x.tail(252), y.tail(252))
            row["retorno_modelo_21"] = float(model.predict(pd.DataFrame([last])[x.columns])[0])
    def validation():
        v = models.overfitting_validation(p.to_frame(ticker), c["validation"], c["backtest"], 252)
        row["pbo"] = float(v[ticker + "_resumen"].iloc[0].pbo)
    def lab():
        result = evaluate_lab(p, c["backtest"], c["advanced"])
        equity = result["equity"].equity
        row["retorno_walk_forward"] = float(equity.iloc[-1] / c["backtest"]["capital"] - 1)
        row["sharpe_walk_forward"] = float(result["tramos"].sharpe_sin_rf.mean())
    def regression():
        result = models.lagged_regressions(p.to_frame(ticker), c["regression"])
        row["r2_regresion_train"] = float(result[ticker + "_metricas"].iloc[0].r2_train)
        row["rmse_regresion_test"] = float(result[ticker + "_metricas"].iloc[0].rmse_test)
    def factor():
        if benchmark is None:
            raise ValueError("Sin índice de referencia SPY.")
        both = pd.concat({ticker: p, "SPY": benchmark}, axis=1).dropna()
        if ticker == "SPY":
            raise ValueError("El activo coincide con la referencia.")
        result = models.factor_models(both, {**c["factor"], "market_ticker": "SPY"}, 252)
        coef = result[ticker + "_coeficientes"]
        row["beta_spy"] = float(coef.loc["MKT", "coeficiente"])
        row["rmse_factor_test"] = float(result[ticker + "_metricas"].iloc[0].rmse_test)
    def voltest():
        cfg = {**c["volatility_forecast"], "model": "ewma", "train": 252, "test": 63}
        result = models.volatility_forecast(p.to_frame(ticker), cfg, c["garch"], 252)
        row["qlike_ewma_test"] = float(result[ticker + "_metricas"].iloc[0].qlike)
    for name, fn in (("tecnico", technical), ("garch", garch), ("machine_learning", ml), ("validacion", validation),
                     ("laboratorio", lab), ("regresion", regression), ("factor", factor),
                     ("volatilidad", voltest)):
        task(name, fn)
    row["modelos_completados"] = 8 - len(errors)
    return row, errors


def interpret(frame, risk):
    """Puntuaciones relativas informativas. Penaliza riesgo y resultados no validados."""
    out = frame.copy()
    for col in ("vol_garch", "retorno_modelo_21", "pbo", "sharpe_walk_forward", "ml_rmse",
                "ml_rmse_referencia"):
        if col not in out:
            out[col] = np.nan
    out["riesgo_relativo"] = (out.volatilidad_anual.rank(pct=True) +
                              (-out.drawdown).rank(pct=True) +
                              out.vol_garch.fillna(out.volatilidad_anual).rank(pct=True)) / 3
    # El objetivo de analistas tiene otro horizonte y se conserva separado del modelo a 21 días.
    out["potencial_21"] = out.retorno_modelo_21
    penalty = {"conservador": 1.5, "moderado": 1.0, "agresivo": .5}[risk]
    skill = (out.ml_rmse < out.ml_rmse_referencia).astype(float)
    out["puntuacion_profunda"] = (out.potencial_21.fillna(0).clip(-.5, .5) * 5
        + out.sentimiento.fillna(0) * .2 + skill * .2
        + out.sharpe_walk_forward.fillna(0).clip(-2, 2) * .1
        - out.riesgo_relativo * penalty - out.pbo.fillna(1) * .15
        - (8 - out.modelos_completados) * .1)
    return out.sort_values("puntuacion_profunda", ascending=False)
