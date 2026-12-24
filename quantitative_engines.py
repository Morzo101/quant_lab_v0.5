"""Motores cuantitativos independientes de la descarga y la interfaz."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from indicators import calculate_rsi


def historical(prices: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    """Estadísticas por activo y correlación sobre sesiones comunes."""
    days = config["trading_days"]
    rf = config["risk_free_rate"]
    returns = prices.pct_change(fill_method=None)
    rows = []
    for ticker, series in prices.items():
        p = series.dropna()
        r = p.pct_change(fill_method=None).dropna()
        if len(r) < 2:
            raise ValueError(f"{ticker}: se necesitan tres precios.")
        dd = p / p.cummax() - 1
        trough = dd.idxmin()
        peak = p.loc[:trough].idxmax()
        recovered = p.loc[trough:][p.loc[trough:] >= p.loc[peak]]
        recovery = (p.index.get_loc(recovered.index[0]) - p.index.get_loc(trough)
                    if len(recovered) else np.nan)
        vol = r.std(ddof=1) * np.sqrt(days)
        rows.append({"ticker": ticker, "retorno_acumulado": p.iloc[-1] / p.iloc[0] - 1,
                     "retorno_anualizado": (p.iloc[-1] / p.iloc[0]) ** (days / len(r)) - 1,
                     "volatilidad_anual": vol,
                     "sharpe": (r.mean() * days - rf) / vol if vol > 0 else np.nan,
                     "asimetria": r.skew(), "curtosis_exceso": r.kurt(),
                     "max_drawdown": dd.min(), "pico": str(peak), "valle": str(trough),
                     "sesiones_recuperacion": recovery,
                     "observaciones": len(r)})
    common = prices.dropna(how="any").pct_change(fill_method=None).dropna(how="any")
    return {"resumen": pd.DataFrame(rows), "rendimientos": returns,
            "distribucion": common.describe(percentiles=[.01, .05, .5, .95, .99]),
            "correlacion": common.corr()}


def technical(ohlcv: pd.DataFrame, c: dict, days: int) -> pd.DataFrame:
    p = ohlcv["Close"]
    out = pd.DataFrame({"close": p})
    for n in c["sma"]:
        out[f"sma_{n}"] = p.rolling(n).mean()
    for n in c["ema"]:
        out[f"ema_{n}"] = p.ewm(span=n, adjust=False, min_periods=n).mean()
    out[f"rsi_{c['rsi_period']}"] = calculate_rsi(p, c["rsi_period"])
    out["rsi_zona"] = pd.Series(np.select(
        [out.iloc[:, -1] < c["rsi_low"], out.iloc[:, -1] > c["rsi_high"]],
        ["sobreventa", "sobrecompra"], default="neutral"), index=p.index).where(
            out.iloc[:, -1].notna())
    fast = p.ewm(span=c["macd_fast"], adjust=False, min_periods=c["macd_fast"]).mean()
    slow = p.ewm(span=c["macd_slow"], adjust=False, min_periods=c["macd_slow"]).mean()
    out["macd"] = fast - slow
    out["macd_signal"] = out["macd"].ewm(
        span=c["macd_signal"], adjust=False, min_periods=c["macd_signal"]).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]
    mid = p.rolling(c["bollinger_period"]).mean()
    width = p.rolling(c["bollinger_period"]).std(ddof=0) * c["bollinger_std"]
    out["bollinger_mid"], out["bollinger_upper"], out["bollinger_lower"] = mid, mid + width, mid - width
    if {"High", "Low"}.issubset(ohlcv.columns):
        tr = pd.concat([ohlcv["High"] - ohlcv["Low"], (ohlcv["High"] - p.shift()).abs(),
                        (ohlcv["Low"] - p.shift()).abs()], axis=1).max(axis=1)
        n = c["atr_period"]
        # Semilla de Wilder con la media simple de los primeros n rangos.
        atr = pd.Series(np.nan, index=p.index)
        if len(tr) >= n:
            atr.iloc[n - 1] = tr.iloc[:n].mean()
            for i in range(n, len(tr)):
                atr.iloc[i] = (atr.iloc[i - 1] * (n - 1) + tr.iloc[i]) / n
        out["atr"] = atr
    if "Volume" in ohlcv:
        out["volume"] = ohlcv["Volume"]
        out["volume_mean"] = ohlcv["Volume"].rolling(c["volume_window"]).mean()
    trend = p.rolling(c["regime_window"]).mean()
    vol = np.log(p / p.shift()).rolling(c["regime_vol_window"]).std() * np.sqrt(days)
    out["trend_average"], out["realized_vol"] = trend, vol
    valid = trend.notna() & vol.notna()
    out["regimen"] = pd.Series(np.where(vol > c["regime_vol_threshold"], "alta_volatilidad",
                               np.where(p >= trend, "alcista", "bajista")), index=p.index).where(valid)
    return out


def fundamental(assets: dict, c: dict, tickers: list[str]) -> pd.DataFrame:
    """Ratios y DCF de flujos libres para la empresa, en una moneda coherente."""
    rows = []
    for ticker in tickers:
        if ticker not in assets:
            rows.append({"ticker": ticker, "estado": "sin datos fundamentales"})
            continue
        a = assets[ticker]
        def ratio(x, y):
            return a[x] / a[y] if x in a and y in a and a[y] > 0 else np.nan
        row = {"ticker": ticker, "estado": "calculado", "per": ratio("price", "eps"),
               "peg": (ratio("price", "eps") / (a["eps_growth"] * 100)
                       if a.get("eps_growth", 0) > 0 else np.nan),
               "pb": ratio("price", "book_value_per_share"),
               "ev_ebitda": ratio("enterprise_value", "ebitda"),
               "roe": ratio("net_income", "equity"), "roic": ratio("nopat", "invested_capital"),
               "margen_bruto": ratio("gross_profit", "revenue"),
               "margen_operativo": ratio("operating_income", "revenue"),
               "deuda_caja": ratio("debt", "cash"),
               "deuda_patrimonio": ratio("debt", "equity"),
               "liquidez_corriente": ratio("current_assets", "current_liabilities"),
               "rendimiento_dividendo": ratio("dividend_per_share", "price"),
               "flujo_caja_libre": a.get("free_cash_flow", np.nan),
               "flujo_caja_libre_reportado": a.get("reported_free_cash_flow", np.nan),
               "dcf_estado": "requiere FCFF, deuda neta y acciones"}
        if a.get("previous_revenue", 0) > 0 and "revenue" in a:
            row["crecimiento_ingresos"] = a["revenue"] / a["previous_revenue"] - 1
        d = c["dcf"]
        if "free_cash_flow" in a and "net_debt" in a and a.get("shares", 0) > 0:
            flows = [a["free_cash_flow"] * (1 + d["growth"]) ** t
                     for t in range(1, d["horizon"] + 1)]
            terminal_flow = flows[-1] * (1 + d["terminal_growth"])
            if d["terminal_margin"] is not None:
                if "revenue" not in a:
                    raise ValueError(f"{ticker}: terminal_margin requiere revenue.")
                terminal_flow = (a["revenue"] * (1 + d["growth"]) ** d["horizon"] *
                                 d["terminal_margin"] * (1 + d["terminal_growth"]))
            pv = sum(f / (1 + d["wacc"]) ** t for t, f in enumerate(flows, 1))
            terminal = terminal_flow / (d["wacc"] - d["terminal_growth"])
            equity = pv + terminal / (1 + d["wacc"]) ** d["horizon"] - a["net_debt"]
            row.update({"dcf_capital": equity, "dcf_por_accion": equity / a["shares"], "dcf_estado": "calculado"})
        rows.append(row)
    return pd.DataFrame(rows)


def strategy_signal(p: pd.Series, strategy: str, c: dict) -> pd.Series:
    """Señal al cierre. NaN indica calentamiento pendiente."""
    if strategy == "buy_hold":
        return pd.Series(1.0, index=p.index)
    if strategy == "sma":
        fast, slow = p.rolling(c["fast"]).mean(), p.rolling(c["slow"]).mean()
        return (fast > slow).astype(float).where(slow.notna())
    if strategy == "macd":
        fast = p.ewm(span=c["macd_fast"], adjust=False, min_periods=c["macd_fast"]).mean()
        slow = p.ewm(span=c["macd_slow"], adjust=False, min_periods=c["macd_slow"]).mean()
        macd = fast - slow
        sig = macd.ewm(span=c["macd_signal"], adjust=False, min_periods=c["macd_signal"]).mean()
        return (macd > sig).astype(float).where(sig.notna())
    if strategy == "momentum":
        m = p.pct_change(c["momentum_window"], fill_method=None)
        return (m > c["momentum_threshold"]).astype(float).where(m.notna())
    if strategy == "combined":
        signals = pd.concat([strategy_signal(p, name, c) for name in c["combined_strategies"]], axis=1)
        active = signals.eq(1).all(axis=1) if c["combined_mode"] == "all" else signals.eq(1).any(axis=1)
        return active.astype(float).where(signals.notna().all(axis=1))
    if strategy == "rsi":
        indicator = calculate_rsi(p, c["rsi_period"])
        enter, exit_ = indicator < c["rsi_low"], indicator > c["rsi_high"]
    elif strategy == "mean_reversion":
        mean = p.rolling(c["mean_window"]).mean()
        std = p.rolling(c["mean_window"]).std()
        indicator = mean
        enter, exit_ = p < mean - c["mean_std"] * std, p >= mean
    elif strategy == "breakout":
        high = p.shift().rolling(c["breakout_window"]).max()
        low = p.shift().rolling(c["breakout_window"]).min()
        indicator = high
        enter, exit_ = p > high, p < low
    else:
        raise ValueError(f"Estrategia desconocida: {strategy}")
    signal = pd.Series(np.nan, index=p.index)
    state = 0.0
    for i in range(len(p)):
        if pd.isna(indicator.iloc[i]):
            continue
        if enter.iloc[i]:
            state = 1.0
        elif exit_.iloc[i]:
            state = 0.0
        signal.iloc[i] = state
    return signal


def simulate_strategy(p: pd.Series, signal: pd.Series, c: dict,
                      days: int = 252, execution_lag: int = 1) -> tuple[pd.DataFrame, dict]:
    """Ejecuta la señal de t al cierre de t+1 con efectivo y acciones fraccionarias."""
    target = signal.shift(execution_lag)
    frame = pd.concat([p.rename("close"), target.rename("target")], axis=1).dropna()
    if len(frame) < 2:
        raise ValueError("Histórico insuficiente después del calentamiento.")
    cash, shares, costs, trades = float(c["capital"]), 0.0, 0.0, 0
    slip = c["slippage_bps"] / 10000
    fee = c["fee"]
    entry_price = None
    pending_exit, blocked = False, False
    values = []
    for i, (date, row) in enumerate(frame.iterrows()):
        price = float(row["close"])
        desired = 0 if i == len(frame) - 1 else int(row["target"])
        if desired not in (0, 1):
            raise ValueError("La señal debe ser 0 o 1.")
        if blocked:
            if desired == 0:
                blocked = False
            desired = 0
        if pending_exit:
            blocked = desired == 1
            desired = 0
            pending_exit = False
        if desired and shares == 0:
            budget = cash * c["exposure"]
            if budget <= fee:
                raise ValueError("Capital insuficiente para pagar la comisión.")
            shares = (budget - fee) / (price * (1 + slip))
            costs += fee + shares * price * slip
            cash -= budget
            entry_price = price
            trades += 1
        elif not desired and shares > 0:
            proceeds = shares * price * (1 - slip) - fee
            if cash + proceeds < 0:
                raise ValueError("El producto de la venta no cubre la comisión.")
            costs += fee + shares * price * slip
            cash, shares = cash + proceeds, 0.0
            entry_price = None
            trades += 1
        if shares > 0 and entry_price is not None:
            change = price / entry_price - 1
            stop, take = c["stop_loss"], c["take_profit"]
            # La salida se ejecuta en el cierre siguiente al que activa el límite.
            pending_exit = ((stop is not None and change <= -stop) or
                            (take is not None and change >= take))
        values.append((cash + shares * price, int(shares > 0)))
    curve = pd.DataFrame(values, index=frame.index, columns=["equity", "position"])
    curve["close"] = frame["close"]
    equity = curve["equity"]
    r = equity.pct_change(fill_method=None)
    r.iloc[0] = equity.iloc[0] / c["capital"] - 1
    vol = r.std() * np.sqrt(days)
    peak = np.maximum.accumulate(np.r_[c["capital"], equity.to_numpy()])[1:]
    metrics = {"retorno_neto": equity.iloc[-1] / c["capital"] - 1,
               "retorno_anualizado": (equity.iloc[-1] / c["capital"]) ** (days / max(len(equity) - 1, 1)) - 1,
               "volatilidad_anual": vol,
               "sharpe_sin_rf": r.mean() * days / vol if vol > 0 else np.nan,
               "max_drawdown": np.min(equity.to_numpy() / peak - 1),
               "transacciones": trades, "costes": costs}
    return curve, metrics


def monte_carlo(prices: pd.DataFrame, c: dict, include_histogram: bool = False):
    """Simula conjuntamente los activos y una cartera de compra y mantenimiento."""
    rng = np.random.default_rng(c["seed"])
    logs = np.log(prices / prices.shift()).dropna(how="any").to_numpy()
    if len(logs) < 3:
        raise ValueError("Se necesitan al menos tres retornos para simular.")
    n_assets = len(prices.columns)
    weights = np.asarray(c["weights"] or [1 / n_assets] * n_assets)
    mu = logs.mean(axis=0)
    cov = np.atleast_2d(np.cov(logs, rowvar=False))
    rows, histograms = [], []
    for model in c["models"]:
        for horizon in c["horizons"]:
            if c["block_size"] > len(logs) and model == "bootstrap":
                raise ValueError("block_size supera el histórico disponible.")
            terminal = np.empty((c["simulations"], n_assets))
            batch_limit = max(1, min(c["chunk_size"], 1_000_000 // (horizon * n_assets)))
            for start in range(0, len(terminal), batch_limit):
                size = min(batch_limit, len(terminal) - start)
                if model == "gbm":
                    sums = rng.multivariate_normal(mu * horizon, cov * horizon, size=size)
                elif model == "student_t":
                    df = c["student_df"]
                    normal = rng.multivariate_normal(np.zeros(n_assets), cov, size=(size, horizon))
                    scale = np.sqrt((df - 2) / rng.chisquare(df, size=(size, horizon, 1)))
                    sums = (mu + normal * scale).sum(axis=1)
                else:
                    block = c["block_size"]
                    starts = rng.integers(0, len(logs), size=(size, (horizon + block - 1) // block))
                    steps = np.arange(horizon)
                    indices = (starts[:, steps // block] + steps % block) % len(logs)
                    sums = logs[indices].sum(axis=1)
                with np.errstate(over="raise", invalid="raise"):
                    terminal[start:start + size] = np.exp(sums)
            alpha = 1 - c["confidence"]
            def summary(factors):
                ret = factors - 1
                q = np.quantile(ret, alpha)
                if include_histogram:
                    counts, edges = np.histogram(ret, bins=c["histogram_bins"])
                    for i, count in enumerate(counts):
                        histograms.append({**hist_context, "limite_inferior": edges[i],
                                           "limite_superior": edges[i + 1], "frecuencia": int(count)})
                return {"retorno_mediano": np.median(ret),
                        "retorno_percentil_inferior": np.quantile(ret, alpha / 2),
                        "retorno_percentil_superior": np.quantile(ret, 1 - alpha / 2),
                        "probabilidad_perdida": np.mean(ret < 0),
                        "var_perdida": -q, "cvar_perdida": -ret[ret <= q].mean()}
            for j, ticker in enumerate(prices.columns):
                hist_context = {"activo": ticker, "modelo": model, "horizonte_sesiones": horizon}
                alpha = 1 - c["confidence"]
                median = np.median(terminal[:, j])
                low, high = np.quantile(terminal[:, j], [alpha / 2, 1 - alpha / 2])
                last = prices[ticker].iloc[-1]
                rows.append({"activo": ticker, "modelo": model, "horizonte_sesiones": horizon,
                             "precio_mediano": median * last,
                             "precio_percentil_inferior": low * last,
                             "precio_percentil_superior": high * last,
                             **summary(terminal[:, j])})
            hist_context = {"activo": "CARTERA", "modelo": model, "horizonte_sesiones": horizon}
            rows.append({"activo": "CARTERA", "modelo": model, "horizonte_sesiones": horizon,
                         **summary(terminal @ weights)})
    result = pd.DataFrame(rows)
    return (result, pd.DataFrame(histograms)) if include_histogram else result


def portfolio(prices: pd.DataFrame, c: dict, days: int) -> dict[str, pd.DataFrame]:
    """Optimización media-varianza, con pesos largos y suma igual a uno."""
    r = prices.pct_change(fill_method=None).dropna(how="any")
    n = len(prices.columns)
    if len(r) < 3 or n < 2:
        raise ValueError("La cartera requiere al menos dos activos y tres retornos comunes.")
    lo, hi = c["min_weight"], c["max_weight"]
    if n * lo > 1 + 1e-10 or n * hi < 1 - 1e-10:
        raise ValueError("Las restricciones de pesos no permiten sumar uno.")
    mu = r.mean().to_numpy() * days
    cov = r.cov().to_numpy() * days
    rf = c["risk_free_rate"]
    def volatility(w):
        return np.sqrt(max(float(w @ cov @ w), 0.0))
    def sharpe(w):
        v = volatility(w)
        return (float(w @ mu) - rf) / v if v > 1e-12 else 0.0
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    def solve(fn, extra=()):
        result = minimize(fn, np.full(n, 1 / n), method="SLSQP",
                          bounds=[(lo, hi)] * n, constraints=constraints + list(extra),
                          options={"ftol": 1e-11, "maxiter": 1000})
        if not result.success or abs(result.x.sum() - 1) > 1e-6:
            raise ValueError(f"No convergió la optimización: {result.message}")
        return result.x
    minimum = solve(lambda w: float(w @ cov @ w))
    best = solve(lambda w: -sharpe(w)) if c["objective"] == "max_sharpe" else minimum
    equal = np.full(n, 1 / n)
    allocations = pd.DataFrame({"objetivo": best, "min_vol": minimum, "equiponderada": equal},
                               index=prices.columns)
    individual_vol = r.std(ddof=1).to_numpy() * np.sqrt(days)
    individual_sharpe = np.divide(mu - rf, individual_vol,
                                  out=np.full(n, np.nan), where=individual_vol > 1e-12)
    individual = pd.DataFrame({"retorno_anual_estimado": mu, "volatilidad_anual": individual_vol,
                               "sharpe_estimado": individual_sharpe}, index=prices.columns)
    individual.index.name = "ticker"
    individual = individual.sort_values("sharpe_estimado", ascending=False, na_position="last")
    capital = c.get("capital", 10000.0)
    def amounts(weights):
        cents = int(round(capital * 100))
        normalized = np.maximum(weights, 0)
        normalized = normalized / normalized.sum()
        raw = normalized * cents
        whole = np.floor(raw).astype(np.int64)
        remainder = cents - int(whole.sum())
        whole[np.argsort(-(raw - whole), kind="stable")[:remainder]] += 1
        return whole / 100
    recommendation = pd.DataFrame({"peso_recomendado": best, "porcentaje": best * 100,
                                    "importe": amounts(best),
                                    "importe_min_vol": amounts(minimum),
                                    "importe_equiponderado": amounts(equal)}, index=prices.columns)
    recommendation.index.name = "ticker"
    metrics = []
    for name in allocations:
        w = allocations[name].to_numpy()
        metrics.append({"asignacion": name, "retorno_anual": w @ mu,
                        "volatilidad_anual": volatility(w), "sharpe": sharpe(w),
                        "indice_diversificacion": (w @ individual_vol) / volatility(w)
                        if volatility(w) > 1e-12 else np.nan,
                        "numero_efectivo_activos": 1 / (w @ w)})
    max_return = solve(lambda w: -float(w @ mu))
    frontier = []
    for target in np.linspace(minimum @ mu, max_return @ mu, c["frontier_points"]):
        try:
            w = solve(lambda w: float(w @ cov @ w),
                      [{"type": "eq", "fun": lambda w, target=target: float(w @ mu - target)}])
            frontier.append({"retorno_objetivo": target, "retorno": w @ mu,
                             "volatilidad": volatility(w), "estado": "ok",
                             **dict(zip(prices.columns, w))})
        except ValueError as exc:
            frontier.append({"retorno_objetivo": target, "estado": str(exc)})
    return {"pesos": allocations, "recomendacion": recommendation, "activos": individual,
            "metricas": pd.DataFrame(metrics),
            "frontera": pd.DataFrame(frontier), "correlacion": r.corr()}


def walk_forward(p: pd.Series, c: dict, backtest: dict, days: int) -> pd.DataFrame:
    """Selecciona ventanas SMA en entrenamiento y evalúa cada tramo futuro aislado."""
    rows = []
    for start in range(c["train"], len(p) - c["test"] + 1, c["test"]):
        train = p.iloc[start - c["train"]:start]
        candidates = []
        for fast in c["fast_windows"]:
            for slow in c["slow_windows"]:
                settings = {**backtest, "fast": fast, "slow": slow}
                sig = strategy_signal(train, "sma", settings)
                try:
                    _, m = simulate_strategy(train, sig, settings, days)
                except ValueError:
                    continue
                score = m["sharpe_sin_rf"]
                if np.isfinite(score):
                    candidates.append((score, fast, slow))
        if not candidates:
            raise ValueError("Ninguna combinación tiene Sharpe válido en entrenamiento.")
        score, fast, slow = max(candidates, key=lambda x: x[0])
        settings = {**backtest, "fast": fast, "slow": slow}
        # Solo se utiliza el pasado para calentar la señal de la primera sesión de prueba.
        end = start + c["test"]
        history = p.iloc[:end]
        signal = strategy_signal(history, "sma", settings)
        # Conserva la señal del último cierre de entrenamiento para ejecutar al cierre siguiente.
        test_prices = history.iloc[start - 1:end]
        test_signal = signal.iloc[start - 1:end]
        _, metrics = simulate_strategy(test_prices, test_signal, settings, days)
        rows.append({"inicio": str(p.index[start]), "fin": str(p.index[end - 1]),
                     "fast": fast, "slow": slow, "sharpe_entrenamiento": score,
                     "diferencia_sharpe_train_test": score - metrics["sharpe_sin_rf"], **metrics})
    if not rows:
        raise ValueError("Histórico insuficiente para un tramo walk-forward completo.")
    return pd.DataFrame(rows)
