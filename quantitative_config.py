"""Configuración versionada del análisis cuantitativo completo."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

DEFAULT_CONFIG = {
    "version": 1,
    "level": "basic",
    "profile": None,
    "seed": None,
    "study": {"budget_minutes": None, "max_trials": None},
    "data": {"source": "yahoo", "tickers": ["AAPL", "ORCL"], "period": "5y",
             "start": None, "end": None, "path": None},
    "modules": ["historical", "technical", "fundamental", "backtest", "monte_carlo", "portfolio"],
    "historical": {"trading_days": 252, "risk_free_rate": 0.0, "weights": []},
    "technical": {"sma": [20, 50, 200], "ema": [12, 26], "rsi_period": 14,
                  "rsi_low": 30, "rsi_high": 70, "macd_fast": 12, "macd_slow": 26,
                  "macd_signal": 9, "bollinger_period": 20, "bollinger_std": 2.0,
                  "atr_period": 14, "regime_window": 50, "regime_vol_window": 20,
                  "regime_vol_threshold": 0.25, "volume_window": 20},
    "fundamental": {"source": "auto", "assets": {}, "dcf": {"growth": 0.05, "wacc": 0.10,
                       "terminal_growth": 0.02, "horizon": 5, "terminal_margin": None}},
    "backtest": {"strategies": ["buy_hold", "sma"], "capital": 10000.0,
                 "fee": 1.0, "slippage_bps": 5.0, "fast": 20, "slow": 50,
                 "exposure": 1.0, "stop_loss": None, "take_profit": None,
                 "rsi_period": 14, "rsi_low": 30, "rsi_high": 70,
                 "macd_fast": 12, "macd_slow": 26, "macd_signal": 9,
                 "momentum_window": 20, "mean_window": 20, "mean_std": 2.0,
                 "momentum_threshold": 0.0, "breakout_window": 20,
                 "combined_strategies": ["sma", "macd"], "combined_mode": "all"},
    "monte_carlo": {"models": ["gbm", "bootstrap"], "simulations": 10000,
                    "horizons": [21, 63, 252], "seed": 42, "chunk_size": 500,
                    "confidence": 0.95, "block_size": 1, "student_df": 5.0,
                    "weights": [], "histogram_bins": 40},
    "portfolio": {"objective": "max_sharpe", "capital": 10000.0, "min_weight": 0.0, "max_weight": 1.0,
                  "frontier_points": 20, "risk_free_rate": 0.0},
    "advanced": {"model": "walk_forward", "train": 504, "test": 63,
                 "fast_windows": [10, 20], "slow_windows": [50, 100]},
    "factor": {"source": "market", "path": None, "market_ticker": None,
               "columns": ["MKT"], "risk_free_column": None, "risk_free_rate": 0.0,
               "test_fraction": 0.2, "hac_lags": 5},
    "regression": {"lags": 5, "market_ticker": None, "test_fraction": 0.2, "hac_lags": 5},
    "garch": {"variant": "garch", "p": 1, "q": 1, "o": 0, "distribution": "normal",
              "mean": "constant", "horizon": 10, "max_iterations": 1000,
              "simulation_paths": 2000, "seed": 42, "tolerance": 1e-8, "hold_back": None},
    "machine_learning": {"model": "ridge", "target": "volatility", "horizon": 5,
                         "lags": 10, "train": 252, "test": 21, "validation_fraction": 0.2,
                         "search_values": [0.1, 1.0, 10.0], "trees": 100, "seed": 42,
                         "min_samples_leaf": 5, "learning_rate": 0.1,
                         "max_features": 1.0, "l2_regularization": 0.0},
    "volatility_forecast": {"model": "garch", "train": 252, "test": 63, "refit": 21,
                            "ewma_lambda": 0.94},
    "validation": {"blocks": 8, "max_splits": 100, "seed": 42,
                   "fast_windows": [10, 20], "slow_windows": [50, 100]},
    "output": "results_complete",
}

MODULES = ("historical", "technical", "fundamental", "backtest", "monte_carlo",
           "portfolio", "advanced", "factor", "regression", "garch", "machine_learning",
           "volatility_forecast", "validation")
DEPTHS = ("simple", "medio", "detallado", "alto", "muy_alto", "ultra")
TIME_SERIES_MODULES = tuple(module for module in MODULES if module != "fundamental")
for _module in TIME_SERIES_MODULES:
    DEFAULT_CONFIG[_module]["window"] = {"start": None, "end": None, "lookback": None}
STRATEGIES = ("buy_hold", "sma", "rsi", "macd", "momentum", "mean_reversion",
              "breakout", "combined")
PERIODS = ("1mo", "3mo", "6mo", "1y", "2y", "3y", "5y", "10y", "max")


def default_config(level: str = "basic") -> dict:
    config = copy.deepcopy(DEFAULT_CONFIG)
    if level not in ("basic", "advanced", "research"):
        raise ValueError("Nivel no válido.")
    config["level"] = level
    if level == "research":
        config["modules"].extend(["advanced", "factor", "regression", "garch",
                                  "machine_learning", "volatility_forecast", "validation"])
        config["monte_carlo"].update(simulations=50_000, models=["gbm", "bootstrap", "student_t"])
    return config


def merge_config(overrides: dict) -> dict:
    """Combina un documento parcial con los valores predeterminados y rechaza claves desconocidas."""
    def merge(base, changes, prefix):
        if not isinstance(changes, dict):
            raise ValueError(f"{prefix or 'configuración'} debe ser un objeto JSON.")
        result = copy.deepcopy(base)
        for key, value in changes.items():
            if key not in base:
                raise ValueError(f"Parámetro desconocido: {prefix}{key}")
            if isinstance(base[key], dict) and key != "assets":
                result[key] = merge(base[key], value, f"{prefix}{key}.")
            else:
                result[key] = copy.deepcopy(value)
        return result

    config = merge(DEFAULT_CONFIG, overrides, "")
    if isinstance(config["data"]["period"], str):
        config["data"]["period"] = config["data"]["period"].strip().lower()
    if config["seed"] is not None:
        for section in ("monte_carlo", "garch", "machine_learning", "validation"):
            config[section]["seed"] = config["seed"]
    validate_config(config)
    return config


def validate_config(c: dict) -> None:
    def number(value, name, minimum=None, maximum=None, integer=False):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} debe ser un número finito.")
        if integer and not isinstance(value, int):
            raise ValueError(f"{name} debe ser un entero.")
        if minimum is not None and value < minimum or maximum is not None and value > maximum:
            raise ValueError(f"{name} fuera del intervalo permitido.")

    def choices(values, allowed, name):
        if (not isinstance(values, list) or not values or
                any(not isinstance(v, str) or v not in allowed for v in values) or
                len(set(values)) != len(values)):
            raise ValueError(f"{name} debe contener opciones únicas de {', '.join(allowed)}.")

    if c["version"] != 1 or c["level"] not in ("basic", "advanced", "research"):
        raise ValueError("Versión o nivel de configuración no válido.")
    if c["profile"] is not None and c["profile"] not in DEPTHS:
        raise ValueError("Perfil de profundidad no válido.")
    if c["seed"] is not None:
        number(c["seed"], "seed común", 0, 4294967295, integer=True)
    if c["study"]["budget_minutes"] is not None:
        number(c["study"]["budget_minutes"], "study.budget_minutes", 0.000001)
    if c["study"]["max_trials"] is not None:
        number(c["study"]["max_trials"], "study.max_trials", 1, integer=True)
    d = c["data"]
    if d["source"] not in ("yahoo", "csv"):
        raise ValueError("data.source debe ser yahoo o csv.")
    if (not isinstance(d["tickers"], list) or not d["tickers"] or
            any(not isinstance(t, str) or not t.strip() or t != t.strip().upper() for t in d["tickers"]) or
            len(set(d["tickers"])) != len(d["tickers"])):
        raise ValueError("Los tickers deben ser símbolos únicos en mayúsculas.")
    if d["period"] not in PERIODS:
        raise ValueError("Periodo no válido.")
    from datetime import date
    for module in TIME_SERIES_MODULES:
        window = c[module]["window"]
        for key in ("start", "end"):
            if window[key] is not None:
                try:
                    date.fromisoformat(window[key])
                except (TypeError, ValueError):
                    raise ValueError(f"{module}.window.{key} debe ser YYYY-MM-DD.") from None
        if window["start"] and window["end"] and window["start"] > window["end"]:
            raise ValueError(f"{module}.window tiene fechas invertidas.")
        if window["lookback"] is not None:
            number(window["lookback"], f"{module}.window.lookback", 3, integer=True)
    for key in ("start", "end"):
        if d[key] is not None:
            try:
                date.fromisoformat(d[key])
            except (TypeError, ValueError):
                raise ValueError(f"data.{key} debe tener formato YYYY-MM-DD.") from None
    if d["end"] and not d["start"]:
        raise ValueError("data.end requiere data.start.")
    if d["start"] and d["end"] and d["end"] < d["start"]:
        raise ValueError("La fecha final precede a la inicial.")
    if d["source"] == "csv" and (not isinstance(d["path"], str) or not d["path"]):
        raise ValueError("data.path es obligatorio para CSV.")
    choices(c["modules"], MODULES, "modules")
    for section, keys in {
        "technical": ("rsi_period", "macd_fast", "macd_slow", "macd_signal", "bollinger_period",
                      "atr_period", "regime_window", "regime_vol_window", "volume_window"),
        "backtest": ("fast", "slow", "rsi_period", "macd_fast", "macd_slow", "macd_signal",
                     "momentum_window", "mean_window", "breakout_window"),
        "historical": ("trading_days",),
        "monte_carlo": ("simulations", "chunk_size", "block_size", "histogram_bins"),
        "portfolio": ("frontier_points",),
        "advanced": ("train", "test"),
    }.items():
        for key in keys:
            number(c[section][key], f"{section}.{key}", 1, integer=True)
    for section, keys in {"technical": ("sma", "ema"), "monte_carlo": ("horizons",),
                          "advanced": ("fast_windows", "slow_windows")}.items():
        for key in keys:
            values = c[section][key]
            if not isinstance(values, list) or not values or len(set(map(str, values))) != len(values):
                raise ValueError(f"{section}.{key} requiere una lista sin duplicados.")
            for value in values:
                number(value, f"{section}.{key}", 1, integer=True)
    for section in ("technical", "backtest"):
        s = c[section]
        number(s["rsi_low"], f"{section}.rsi_low", 0, 100)
        number(s["rsi_high"], f"{section}.rsi_high", 0, 100)
        if s["rsi_low"] >= s["rsi_high"] or s["macd_fast"] >= s["macd_slow"]:
            raise ValueError(f"Umbrales o ventanas incompatibles en {section}.")
    if c["backtest"]["fast"] >= c["backtest"]["slow"]:
        raise ValueError("backtest.fast debe ser menor que slow.")
    choices(c["backtest"]["strategies"], STRATEGIES, "backtest.strategies")
    choices(c["backtest"]["combined_strategies"], tuple(s for s in STRATEGIES if s != "combined"),
            "backtest.combined_strategies")
    if c["backtest"]["combined_mode"] not in ("all", "any"):
        raise ValueError("combined_mode debe ser all o any.")
    number(c["backtest"]["momentum_threshold"], "momentum_threshold")
    choices(c["monte_carlo"]["models"], ("gbm", "bootstrap", "student_t"), "monte_carlo.models")
    number(c["monte_carlo"]["seed"], "seed", 0, integer=True)
    number(c["monte_carlo"]["confidence"], "confidence", 0.5, 0.9999)
    number(c["monte_carlo"]["student_df"], "student_df", 2.00001)
    for section in ("historical", "monte_carlo"):
        weights = c[section]["weights"]
        if not isinstance(weights, list):
            raise ValueError(f"{section}.weights debe ser una lista.")
        if weights:
            if len(weights) != len(d["tickers"]):
                raise ValueError("weights debe tener un peso por ticker, en el mismo orden.")
            for weight in weights:
                number(weight, f"{section}.weights", 0, 1)
            if abs(sum(weights) - 1) > 1e-8:
                raise ValueError("Los pesos de cartera deben sumar uno.")
    number(c["backtest"]["capital"], "capital", 0.000001)
    number(c["backtest"]["fee"], "fee", 0)
    number(c["backtest"]["slippage_bps"], "slippage_bps", 0, 9999)
    number(c["backtest"]["exposure"], "exposure", 0.000001, 1)
    for key in ("stop_loss", "take_profit"):
        if c["backtest"][key] is not None:
            number(c["backtest"][key], key, 0.000001)
    if c["backtest"]["stop_loss"] is not None and c["backtest"]["stop_loss"] >= 1:
        raise ValueError("stop_loss debe ser menor que uno.")
    if c["technical"]["regime_vol_window"] < 2 or c["backtest"]["mean_window"] < 2:
        raise ValueError("Las ventanas de desviación típica deben ser al menos dos.")
    number(c["backtest"]["mean_std"], "mean_std", 0.000001)
    number(c["technical"]["bollinger_std"], "bollinger_std", 0.000001)
    number(c["technical"]["regime_vol_threshold"], "regime_vol_threshold", 0)
    number(c["historical"]["risk_free_rate"], "historical.risk_free_rate")
    p = c["portfolio"]
    number(p["capital"], "portfolio.capital", 0.01)
    if p["objective"] not in ("max_sharpe", "min_vol"):
        raise ValueError("Objetivo de cartera no válido.")
    number(p["min_weight"], "min_weight", 0, 1)
    number(p["max_weight"], "max_weight", 0, 1)
    number(p["risk_free_rate"], "portfolio.risk_free_rate")
    if p["min_weight"] > p["max_weight"]:
        raise ValueError("min_weight supera max_weight.")
    if c["advanced"]["model"] != "walk_forward":
        raise ValueError("Solo walk_forward está implementado en advanced.")
    if max(c["advanced"]["fast_windows"]) >= min(c["advanced"]["slow_windows"]):
        raise ValueError("Todas las ventanas rápidas deben ser menores que las lentas.")
    f = c["fundamental"]
    if f["source"] not in ("auto", "manual", "yahoo"):
        raise ValueError("fundamental.source debe ser auto, manual o yahoo.")
    if not isinstance(f["assets"], dict) or any(not isinstance(v, dict) for v in f["assets"].values()):
        raise ValueError("fundamental.assets debe ser un objeto de fichas por ticker.")
    fields = ("price", "eps", "eps_growth", "book_value_per_share", "enterprise_value",
              "ebitda", "net_income", "equity", "invested_capital", "nopat", "revenue",
              "previous_revenue", "gross_profit", "operating_income", "debt", "cash",
              "current_assets", "current_liabilities", "free_cash_flow", "dividend_per_share",
              "shares", "net_debt", "reported_free_cash_flow")
    for ticker, asset in f["assets"].items():
        for key, value in asset.items():
            if key not in fields:
                raise ValueError(f"Campo fundamental desconocido: {ticker}.{key}")
            number(value, f"{ticker}.{key}")
    dcf = f["dcf"]
    number(dcf["horizon"], "dcf.horizon", 1, integer=True)
    for key in ("growth", "wacc", "terminal_growth"):
        number(dcf[key], f"dcf.{key}", -0.999)
    if dcf["wacc"] <= dcf["terminal_growth"]:
        raise ValueError("WACC debe superar el crecimiento terminal.")
    if dcf["terminal_margin"] is not None:
        number(dcf["terminal_margin"], "dcf.terminal_margin", 0, 1)
    factor = c["factor"]
    if factor["source"] not in ("market", "csv"):
        raise ValueError("factor.source debe ser market o csv.")
    if factor["source"] == "csv" and (not isinstance(factor["path"], str) or not factor["path"]):
        raise ValueError("factor.path es obligatorio para factores CSV.")
    if (not isinstance(factor["columns"], list) or not factor["columns"] or
            any(not isinstance(x, str) or not x or x in ("Date", "const") for x in factor["columns"]) or
            len(set(factor["columns"])) != len(factor["columns"])):
        raise ValueError("factor.columns requiere nombres únicos.")
    if factor["source"] == "market" and factor["columns"] != ["MKT"]:
        raise ValueError("La fuente market utiliza el factor MKT.")
    if factor["risk_free_column"] is not None and not isinstance(factor["risk_free_column"], str):
        raise ValueError("risk_free_column debe ser un nombre o null.")
    if factor["risk_free_column"] and factor["risk_free_column"] in factor["columns"]:
        raise ValueError("La tasa libre de riesgo debe usar una columna independiente.")
    for section in ("factor", "regression"):
        s = c[section]
        number(s["test_fraction"], f"{section}.test_fraction", 0.05, 0.8)
        number(s["hac_lags"], f"{section}.hac_lags", 0, integer=True)
        if s["market_ticker"] is not None and s["market_ticker"] not in d["tickers"]:
            raise ValueError(f"{section}.market_ticker debe figurar en data.tickers.")
    number(factor["risk_free_rate"], "factor.risk_free_rate")
    number(c["regression"]["lags"], "regression.lags", 1, integer=True)
    g = c["garch"]
    for key in ("p", "q", "horizon", "max_iterations", "simulation_paths"):
        number(g[key], f"garch.{key}", 1, integer=True)
    number(g["seed"], "garch.seed", 0, 4294967295, integer=True)
    number(g["tolerance"], "garch.tolerance", 1e-14)
    if g["hold_back"] is not None:
        number(g["hold_back"], "garch.hold_back", max(g["p"], g["o"], g["q"]), integer=True)
    number(g["o"], "garch.o", 0, g["p"], integer=True)
    if g["variant"] not in ("garch", "egarch") or g["distribution"] not in ("normal", "t", "skewt") or g["mean"] not in ("constant", "zero"):
        raise ValueError("Distribución o media GARCH no válida.")
    ml = c["machine_learning"]
    if ml["model"] not in ("ridge", "random_forest", "hist_gradient_boosting") or ml["target"] not in ("return", "volatility"):
        raise ValueError("Modelo o objetivo de machine learning no válido.")
    for key in ("horizon", "lags", "train", "test", "trees"):
        number(ml[key], f"machine_learning.{key}", 1, integer=True)
    number(ml["seed"], "machine_learning.seed", 0, 4294967295, integer=True)
    number(ml["min_samples_leaf"], "min_samples_leaf", 1, integer=True)
    number(ml["learning_rate"], "learning_rate", 0.000001, 1)
    number(ml["max_features"], "max_features", 0.000001, 1)
    number(ml["l2_regularization"], "l2_regularization", 0)
    number(ml["validation_fraction"], "validation_fraction", 0.05, 0.5)
    if not isinstance(ml["search_values"], list) or not ml["search_values"]:
        raise ValueError("search_values requiere una lista de valores.")
    for value in ml["search_values"]:
        number(value, "search_values", 0.000001, integer=ml["model"] != "ridge")
    if ml["model"] == "hist_gradient_boosting" and min(ml["search_values"]) < 2:
        raise ValueError("HistGradientBoosting requiere al menos dos hojas.")
    vf = c["volatility_forecast"]
    if vf["model"] not in ("garch", "ewma", "historical"):
        raise ValueError("Modelo de predicción de volatilidad no válido.")
    for key in ("train", "test", "refit"):
        number(vf[key], f"volatility_forecast.{key}", 1, integer=True)
    number(vf["ewma_lambda"], "ewma_lambda", 0.000001, 0.999999)
    v = c["validation"]
    number(v["blocks"], "validation.blocks", 4, integer=True)
    if v["blocks"] % 2:
        raise ValueError("validation.blocks debe ser par.")
    number(v["max_splits"], "validation.max_splits", 1, integer=True)
    number(v["seed"], "validation.seed", 0, integer=True)
    for key in ("fast_windows", "slow_windows"):
        if not isinstance(v[key], list) or not v[key]:
            raise ValueError(f"validation.{key} requiere una lista.")
        for value in v[key]:
            number(value, f"validation.{key}", 1, integer=True)
    if max(v["fast_windows"]) >= min(v["slow_windows"]):
        raise ValueError("Las ventanas rápidas de validación deben ser menores que las lentas.")
    if not isinstance(c["output"], str) or not c["output"]:
        raise ValueError("output debe ser una ruta.")


def load_config(path: Path) -> dict:
    return merge_config(json.loads(path.read_text(encoding="utf-8")))


def save_config(config: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
