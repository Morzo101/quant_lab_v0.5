"""Modelos avanzados y validación temporal para Quant Lab."""

from __future__ import annotations

from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from quantitative_engines import simulate_strategy, strategy_signal


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Retornos simples calculados sobre sesiones comunes sin rellenar precios."""
    return prices.dropna(how="any").pct_change(fill_method=None).dropna(how="any")


def regression_fit(y: pd.Series, x: pd.DataFrame, test_fraction: float,
                   hac_lags: int) -> dict[str, pd.DataFrame]:
    """OLS cronológico con errores HAC y evaluación en el tramo reservado."""
    import statsmodels.api as sm

    frame = pd.concat([y.rename("__target"), x], axis=1).dropna()
    n_train = int(len(frame) * (1 - test_fraction))
    if n_train <= x.shape[1] + 2 or len(frame) - n_train < 2:
        raise ValueError("Observaciones insuficientes para regresión y prueba.")
    train, test = frame.iloc[:n_train], frame.iloc[n_train:]
    x_train = sm.add_constant(train[x.columns], has_constant="add")
    if np.linalg.matrix_rank(x_train.to_numpy()) < x_train.shape[1]:
        raise ValueError("Los regresores presentan colinealidad perfecta.")
    fit = sm.OLS(train["__target"], x_train).fit(
        cov_type="HAC", cov_kwds={"maxlags": min(hac_lags, n_train - 1)})
    x_test = sm.add_constant(test[x.columns], has_constant="add")
    prediction = pd.Series(fit.predict(x_test), index=test.index)
    ci = fit.conf_int()
    coefficients = pd.DataFrame({"coeficiente": fit.params, "error_hac": fit.bse,
                                 "p_valor": fit.pvalues, "ic_95_inferior": ci.iloc[:, 0],
                                 "ic_95_superior": ci.iloc[:, 1]})
    error = test["__target"] - prediction
    metrics = pd.DataFrame([{"observaciones_train": len(train), "observaciones_test": len(test),
                             "r2_train": fit.rsquared, "rmse_test": np.sqrt(np.mean(error**2)),
                             "mae_test": np.mean(np.abs(error)),
                             "inicio_test": str(test.index[0]), "fin_test": str(test.index[-1])}])
    return {"coeficientes": coefficients, "metricas": metrics,
            "prueba": pd.DataFrame({"real": test["__target"], "estimado": prediction, "error": error})}


def factor_models(prices: pd.DataFrame, c: dict, days: int) -> dict[str, pd.DataFrame]:
    """Modelos factoriales contemporáneos de retornos en exceso."""
    returns = daily_returns(prices)
    if c["source"] == "market":
        market = c["market_ticker"] or prices.columns[0]
        rf = pd.Series(c["risk_free_rate"] / days, index=returns.index)
        factors = pd.DataFrame({"MKT": returns[market] - rf})
        targets = [t for t in returns if t != market]
        if not targets:
            raise ValueError("El factor de mercado requiere un activo distinto del índice de referencia.")
    else:
        raw = pd.read_csv(Path(c["path"]).expanduser())
        if "Date" not in raw:
            raise ValueError("El CSV de factores requiere Date.")
        raw.index = pd.DatetimeIndex(pd.to_datetime(raw.pop("Date"), errors="raise", utc=True)).tz_convert(None).normalize()
        if raw.index.has_duplicates:
            raise ValueError("El CSV de factores contiene fechas duplicadas.")
        required = list(c["columns"]) + ([c["risk_free_column"]] if c["risk_free_column"] else [])
        if any(col not in raw for col in required):
            raise ValueError("Faltan columnas en el CSV de factores.")
        raw = raw[required].apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)
        factors = raw[c["columns"]].sort_index()
        rf = (raw[c["risk_free_column"]] if c["risk_free_column"] else
              pd.Series(c["risk_free_rate"] / days, index=raw.index))
        targets = list(returns)
    outputs = {}
    for ticker in targets:
        result = regression_fit(returns[ticker] - rf, factors, c["test_fraction"], c["hac_lags"])
        for name, table in result.items():
            outputs[f"{ticker}_{name}"] = table
    return outputs


def lagged_regressions(prices: pd.DataFrame, c: dict) -> dict[str, pd.DataFrame]:
    """Regresión de retornos sobre retardos conocidos al cierre anterior."""
    returns = prices.pct_change(fill_method=None)
    outputs = {}
    for ticker in returns:
        y = returns[ticker]
        features = {f"ret_lag_{lag}": y.shift(lag) for lag in range(1, c["lags"] + 1)}
        market = c["market_ticker"]
        if market and market != ticker:
            market_returns = prices[market].dropna().pct_change(fill_method=None)
            for lag in range(1, c["lags"] + 1):
                features[f"market_lag_{lag}"] = market_returns.shift(lag)
        result = regression_fit(y, pd.DataFrame(features), c["test_fraction"], c["hac_lags"])
        for name, table in result.items():
            outputs[f"{ticker}_{name}"] = table
    return outputs


def garch_model(returns: pd.Series, c: dict):
    from arch import arch_model

    return arch_model(returns.to_numpy(dtype=float) * 100, mean=c["mean"],
                      vol=c["variant"], p=c["p"], o=c["o"], q=c["q"],
                      dist=c["distribution"], hold_back=c["hold_back"], rescale=False)


def fit_garch(returns: pd.Series, c: dict):
    """Ajusta GARCH/GJR-GARCH en unidades porcentuales para estabilidad numérica."""
    if len(returns) < max(30, 5 * (c["p"] + c["o"] + c["q"])):
        raise ValueError("Histórico insuficiente para estimar GARCH.")
    model = garch_model(returns, c)
    fit = model.fit(disp="off", show_warning=False, tol=c["tolerance"],
                    options={"maxiter": c["max_iterations"]})
    if fit.convergence_flag != 0 or not np.isfinite(fit.params).all():
        raise ValueError(f"GARCH no convergió, código {fit.convergence_flag}.")
    return model, fit


def garch_forecast(fit, horizon: int, c: dict):
    """EGARCH multipaso utiliza simulaciones reproducibles."""
    if c["variant"] != "egarch" or horizon == 1:
        return fit.forecast(horizon=horizon, reindex=False)
    distribution = fit.model.distribution
    seeded = type(distribution)(seed=c["seed"])
    names = distribution.parameter_names()
    rng = seeded.simulate(fit.params[names].to_numpy())
    return fit.forecast(horizon=horizon, method="simulation", simulations=c["simulation_paths"],
                        rng=rng, reindex=False)


def garch_analysis(prices: pd.DataFrame, c: dict, days: int) -> dict[str, pd.DataFrame]:
    outputs = {}
    for ticker in prices:
        r = prices[ticker].dropna().pct_change(fill_method=None).dropna()
        _, fit = fit_garch(r, c)
        forecast = garch_forecast(fit, c["horizon"], c)
        variance = forecast.variance.iloc[-1].to_numpy() / 10000
        outputs[f"{ticker}_parametros"] = pd.DataFrame({"valor": fit.params, "error": fit.std_err,
                                                       "p_valor": fit.pvalues})
        outputs[f"{ticker}_prediccion"] = pd.DataFrame({
            "sesiones": np.arange(1, c["horizon"] + 1), "varianza": variance,
            "volatilidad_anual": np.sqrt(variance * days)})
        outputs[f"{ticker}_ajuste"] = pd.DataFrame([{
            "aic": fit.aic, "bic": fit.bic, "log_verosimilitud": fit.loglikelihood,
            "observaciones": fit.nobs}])
    return outputs


def volatility_forecast(prices: pd.DataFrame, c: dict, garch: dict, days: int) -> dict[str, pd.DataFrame]:
    """Evalúa pronósticos de segundo momento a un paso sobre un tramo reservado."""
    outputs = {}
    for ticker in prices:
        r = prices[ticker].dropna().pct_change(fill_method=None).dropna()
        if c["train"] < 30 or len(r) < c["train"] + c["test"]:
            raise ValueError(f"{ticker}: histórico insuficiente para validar volatilidad.")
        start = len(r) - c["test"]
        params, rows = None, []
        for i in range(start, len(r)):
            past = r.iloc[i - c["train"]:i]
            if c["model"] == "garch":
                if params is None or (i - start) % c["refit"] == 0:
                    _, fit = fit_garch(past, garch)
                    params = fit.params
                else:
                    model = garch_model(past, garch)
                    fit = model.fix(params)
                forecast = fit.forecast(horizon=1, reindex=False)
                moment = (float(forecast.variance.iloc[-1, 0]) +
                          float(forecast.mean.iloc[-1, 0])**2) / 10000
            elif c["model"] == "ewma":
                moment = float(np.mean(past.to_numpy()**2))
                for value in past:
                    moment = c["ewma_lambda"] * moment + (1 - c["ewma_lambda"]) * value**2
            else:
                moment = float(np.mean(past.to_numpy()**2))
            moment = max(moment, 1e-14)
            actual = float(r.iloc[i]**2)
            rows.append({"fecha": r.index[i], "segundo_momento": moment, "realizado": actual,
                         "volatilidad_anual": np.sqrt(moment * days),
                         "qlike": np.log(moment) + actual / moment,
                         "error_cuadrado": (actual - moment)**2})
        table = pd.DataFrame(rows).set_index("fecha")
        outputs[f"{ticker}_predicciones"] = table
        outputs[f"{ticker}_metricas"] = pd.DataFrame([{
            "qlike": table.qlike.mean(), "mse_segundo_momento": table.error_cuadrado.mean(),
            "observaciones": len(table)}])
    return outputs


def supervised_features(p: pd.Series, c: dict, days: int):
    """Características al cierre t y etiquetas de t+1 a t+h."""
    r = p.pct_change(fill_method=None)
    features = {f"ret_{lag}": r.shift(lag) for lag in range(c["lags"])}
    features["media"] = r.rolling(c["lags"]).mean()
    features["volatilidad"] = r.rolling(max(2, c["lags"])).std()
    features["momentum"] = p.pct_change(c["lags"], fill_method=None)
    x = pd.DataFrame(features)
    future = pd.concat([r.shift(-i) for i in range(1, c["horizon"] + 1)], axis=1)
    if c["target"] == "volatility":
        y = np.sqrt((future**2).mean(axis=1, skipna=False) * days)
    else:
        y = (1 + future).prod(axis=1, skipna=False) - 1
    positions = pd.Series(np.arange(len(p)), index=p.index, name="posicion")
    frame = x.join(y.rename("__target")).join(positions).dropna()
    return frame[x.columns], frame["__target"], frame["posicion"].astype(int)


def make_estimator(c: dict, value):
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if c["model"] == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=float(value)))
    if c["model"] == "random_forest":
        return RandomForestRegressor(n_estimators=c["trees"], max_depth=int(value),
                                     min_samples_leaf=c["min_samples_leaf"], max_features=c["max_features"],
                                     random_state=c["seed"], n_jobs=1)
    return HistGradientBoostingRegressor(max_iter=c["trees"], max_leaf_nodes=int(value),
                                         min_samples_leaf=c["min_samples_leaf"],
                                         learning_rate=c["learning_rate"],
                                         l2_regularization=c["l2_regularization"], early_stopping=False,
                                         random_state=c["seed"])


def machine_learning(prices: pd.DataFrame, c: dict, days: int) -> dict[str, pd.DataFrame]:
    """Walk-forward con purga por fin de etiqueta y búsqueda temporal interna."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from threadpoolctl import threadpool_limits

    outputs = {}
    for ticker in prices:
        p = prices[ticker].dropna()
        x, y, pos = supervised_features(p, c, days)
        horizon = c["horizon"]
        predictions, folds = [], []
        first = c["train"] + horizon - 1
        for start in range(first, len(x), c["test"]):
            test = np.arange(start, min(start + c["test"], len(x)))
            decision = int(pos.iloc[start])
            train = np.flatnonzero((pos.to_numpy() + horizon <= decision) &
                                   (np.arange(len(x)) < start))[-c["train"]:]
            if len(train) < c["train"]:
                continue
            n_val = max(2, int(len(train) * c["validation_fraction"]))
            val = train[-n_val:]
            val_decision = int(pos.iloc[val[0]])
            inner = train[(pos.iloc[train].to_numpy() + horizon <= val_decision)]
            if len(inner) < 10:
                raise ValueError("Entrenamiento interno insuficiente tras purgar etiquetas.")
            scores = []
            with threadpool_limits(limits=1):
                for value in c["search_values"]:
                    model = make_estimator(c, value)
                    model.fit(x.iloc[inner], y.iloc[inner])
                    estimate = model.predict(x.iloc[val])
                    scores.append((mean_squared_error(y.iloc[val], estimate), value))
                score, best = min(scores, key=lambda pair: pair[0])
                model = make_estimator(c, best)
                model.fit(x.iloc[train], y.iloc[train])
                in_sample = model.predict(x.iloc[train])
                estimate = model.predict(x.iloc[test])
            if c["target"] == "volatility":
                estimate = np.maximum(estimate, 0)
            baseline = float(y.iloc[train].mean())
            folds.append({"inicio_test": str(x.index[test[0]]), "fin_test": str(x.index[test[-1]]),
                          "fin_etiquetas_train": str(p.index[int(pos.iloc[train[-1]]) + horizon]),
                          "inicio_validacion": str(x.index[val[0]]), "parametro": best,
                          "mse_validacion": score,
                          "mse_train": mean_squared_error(y.iloc[train], in_sample),
                          "mse_test": mean_squared_error(y.iloc[test], estimate),
                          "candidatos": len(scores)})
            for j, k in enumerate(test):
                predictions.append({"fecha": x.index[k], "fin_etiqueta": p.index[int(pos.iloc[k]) + horizon],
                                    "real": y.iloc[k], "estimado": estimate[j], "referencia": baseline})
        if not predictions:
            raise ValueError(f"{ticker}: histórico insuficiente para machine learning fuera de muestra.")
        table = pd.DataFrame(predictions).set_index("fecha")
        outputs[f"{ticker}_predicciones"] = table
        outputs[f"{ticker}_tramos"] = pd.DataFrame(folds)
        outputs[f"{ticker}_metricas"] = pd.DataFrame([{
            "rmse": np.sqrt(mean_squared_error(table.real, table.estimado)),
            "mae": mean_absolute_error(table.real, table.estimado),
            "r2": r2_score(table.real, table.estimado),
            "rmse_referencia": np.sqrt(mean_squared_error(table.real, table.referencia)),
            "observaciones": len(table)}])
    return outputs


def overfitting_validation(prices: pd.DataFrame, c: dict, backtest: dict,
                           days: int) -> dict[str, pd.DataFrame]:
    """CSCV y probabilidad de sobreajuste para una cuadrícula de cruces SMA."""
    outputs = {}
    for ticker in prices:
        p = prices[ticker].dropna()
        slow_max = max(c["slow_windows"])
        if len(p) < slow_max + c["blocks"] + 2:
            raise ValueError(f"{ticker}: histórico insuficiente para CSCV.")
        candidates = {}
        for fast in dict.fromkeys(c["fast_windows"]):
            for slow in dict.fromkeys(c["slow_windows"]):
                settings = {**backtest, "fast": fast, "slow": slow}
                signal = strategy_signal(p, "sma", settings).iloc[slow_max - 1:]
                curve, _ = simulate_strategy(p.loc[signal.index], signal, settings, days)
                returns = curve.equity.pct_change(fill_method=None)
                returns.iloc[0] = curve.equity.iloc[0] / settings["capital"] - 1
                candidates[f"sma_{fast}_{slow}"] = returns
        matrix = pd.DataFrame(candidates).dropna()
        if matrix.shape[1] < 2 or len(matrix) < c["blocks"] * 2:
            raise ValueError("CSCV requiere al menos dos candidatos y suficientes sesiones.")
        blocks = np.array_split(np.arange(len(matrix)), c["blocks"])
        total = comb(c["blocks"], c["blocks"] // 2)
        if total <= c["max_splits"]:
            splits = list(combinations(range(c["blocks"]), c["blocks"] // 2))
        else:
            rng = np.random.default_rng(c["seed"])
            sampled = set()
            while len(sampled) < c["max_splits"]:
                sampled.add(tuple(sorted(rng.choice(c["blocks"], c["blocks"] // 2,
                                                    replace=False).tolist())))
            splits = sorted(sampled)
        def scores(indices):
            sample = matrix.iloc[indices]
            std = sample.std(ddof=1)
            return (sample.mean() / std.where(std > 1e-14)).fillna(-np.inf) * np.sqrt(days)
        rows = []
        for subset in splits:
            train_idx = np.concatenate([blocks[i] for i in subset])
            test_idx = np.concatenate([blocks[i] for i in range(c["blocks"]) if i not in subset])
            train_score, test_score = scores(train_idx), scores(test_idx)
            if not np.isfinite(train_score).any() or not np.isfinite(test_score).any():
                continue
            winner = train_score.idxmax()
            rank = test_score.rank(method="average", ascending=True)[winner]
            percentile = rank / (len(test_score) + 1)
            rows.append({"bloques_train": ",".join(map(str, subset)), "ganador": winner,
                         "sharpe_train": train_score[winner], "sharpe_test": test_score[winner],
                         "rango_test": percentile, "logit": np.log(percentile / (1 - percentile))})
        if not rows:
            raise ValueError("Ninguna partición CSCV tiene Sharpe válido.")
        table = pd.DataFrame(rows)
        outputs[f"{ticker}_particiones"] = table
        outputs[f"{ticker}_resumen"] = pd.DataFrame([{
            "pbo": np.mean(table.logit <= 0), "particiones_validas": len(table),
            "particiones_posibles": total, "candidatos": matrix.shape[1],
            "sharpe_train_medio": table.sharpe_train.mean(),
            "sharpe_test_medio": table.sharpe_test.replace(-np.inf, np.nan).mean()}])
        outputs[f"{ticker}_retornos_candidatos"] = matrix
    return outputs
