"""Cálculo de indicadores técnicos a partir de series de precios ajustados.

El módulo no descarga datos ni genera gráficos: recibe una serie de cierres y
 devuelve las columnas calculadas. Esta separación facilita las pruebas y la
 reutilización de los cálculos en otros módulos del proyecto.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Calcula el RSI mediante el suavizado de Wilder.

    El primer valor se calcula con la media simple de las primeras `period`
    variaciones. Los siguientes utilizan la recurrencia de Wilder.
    """
    if period <= 0:
        raise ValueError("El periodo del RSI debe ser un entero positivo.")

    prices = pd.to_numeric(close, errors="coerce").astype(float)
    if prices.isna().any():
        raise ValueError("La serie de precios del RSI no puede contener valores nulos.")

    values = prices.to_numpy(dtype=float)
    result = np.full(len(values), np.nan, dtype=float)
    if len(values) <= period:
        return pd.Series(result, index=prices.index, name=f"rsi_{period}")

    changes = np.diff(values)
    gains = np.maximum(changes, 0.0)
    losses = np.maximum(-changes, 0.0)

    average_gain = float(np.mean(gains[:period]))
    average_loss = float(np.mean(losses[:period]))

    def to_rsi(gain: float, loss: float) -> float:
        if loss == 0.0:
            return 50.0 if gain == 0.0 else 100.0
        relative_strength = gain / loss
        return 100.0 - (100.0 / (1.0 + relative_strength))

    result[period] = to_rsi(average_gain, average_loss)

    for position in range(period + 1, len(values)):
        change_index = position - 1
        average_gain = (
            average_gain * (period - 1) + gains[change_index]
        ) / period
        average_loss = (
            average_loss * (period - 1) + losses[change_index]
        ) / period
        result[position] = to_rsi(average_gain, average_loss)

    return pd.Series(result, index=prices.index, name=f"rsi_{period}")


def calculate_indicators(
    close: pd.Series,
    rsi_period: int = 14,
    volatility_window: int = 20,
) -> pd.DataFrame:
    """Devuelve indicadores calculados sobre una serie de cierres ajustados.

    Columnas:
      - close: precio de cierre ajustado.
      - sma_50 / sma_200: medias móviles simples de 50 y 200 sesiones.
      - rsi_14: RSI de Wilder (14 sesiones por defecto).
      - macd / macd_signal / macd_histogram: MACD 12-26-9.
      - volatility_20d_ann_pct: volatilidad anualizada de retornos logarítmicos,
        calculada con una ventana móvil de 20 sesiones.

    Los indicadores solo usan datos de la fecha actual o anteriores. Los valores
    iniciales quedan como NaN hasta que hay observaciones suficientes.
    """
    if volatility_window <= 1:
        raise ValueError("La ventana de volatilidad debe ser mayor que uno.")

    prices = pd.to_numeric(close, errors="coerce").dropna().astype(float).sort_index()
    if prices.empty:
        raise ValueError("No hay precios válidos para calcular indicadores.")
    if (prices <= 0).any():
        raise ValueError("Los precios deben ser positivos.")

    result = pd.DataFrame(index=prices.index)
    result["close"] = prices

    # Medias móviles simples: necesitan 50 y 200 cierres respectivamente.
    result["sma_50"] = prices.rolling(window=50, min_periods=50).mean()
    result["sma_200"] = prices.rolling(window=200, min_periods=200).mean()

    # RSI con suavizado de Wilder.
    result[f"rsi_{rsi_period}"] = calculate_rsi(prices, period=rsi_period)

    # MACD estándar: EMA(12) - EMA(26), señal EMA(9) del propio MACD.
    ema_12 = prices.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_26 = prices.ewm(span=26, adjust=False, min_periods=26).mean()
    result["macd"] = ema_12 - ema_26
    result["macd_signal"] = result["macd"].ewm(
        span=9, adjust=False, min_periods=9
    ).mean()
    result["macd_histogram"] = result["macd"] - result["macd_signal"]

    # Volatilidad realizada: desviación típica de retornos logarítmicos diarios.
    log_returns = np.log(prices / prices.shift(1))
    rolling_volatility = log_returns.rolling(
        window=volatility_window, min_periods=volatility_window
    ).std(ddof=1)
    result[f"volatility_{volatility_window}d_ann_pct"] = (
        rolling_volatility * np.sqrt(TRADING_DAYS) * 100.0
    )

    return result
