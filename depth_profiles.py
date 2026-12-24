"""Perfiles de profundidad y estudios reproducibles para el análisis completo."""
from __future__ import annotations

import copy
import csv
import html
import json
import random
import time
from pathlib import Path

from quantitative_config import DEPTHS, MODULES, default_config, merge_config

# Las duraciones son objetivos de trabajo, sujetas al equipo y al histórico.
PROFILES = {
    "simple": {"label": "Simple", "minutes": None, "trials": 8, "sims": 2000, "trees": 20},
    "medio": {"label": "Medianamente simple", "minutes": None, "trials": 32, "sims": 8000, "trees": 50},
    "detallado": {"label": "Detallado", "minutes": 15, "trials": 50000, "sims": 20000, "trees": 100},
    "alto": {"label": "Alto", "minutes": 42.5, "trials": 50000, "sims": 40000, "trees": 150},
    "muy_alto": {"label": "Muy alto", "minutes": 75, "trials": 50000, "sims": 80000, "trees": 250},
    "ultra": {"label": "Ultra", "minutes": 150, "trials": 50000, "sims": 150000, "trees": 400},
}


def profile_config(profile="simple", seed=42, base=None):
    if profile not in DEPTHS:
        raise ValueError("Perfil desconocido.")
    c = copy.deepcopy(base) if base is not None else default_config("research")
    p = PROFILES[profile]
    level = DEPTHS.index(profile)
    c.update(level="research", profile=profile, seed=seed, modules=list(MODULES))
    c["study"] = {"budget_minutes": p["minutes"], "max_trials": p["trials"]}
    c["monte_carlo"].update(simulations=p["sims"], models=["gbm", "bootstrap", "student_t"],
                            horizons=[21, 63, 252] if level < 2 else [21, 63, 126, 252, 504])
    c["backtest"]["strategies"] = ["buy_hold", "sma", "rsi", "macd", "momentum",
                                  "mean_reversion", "breakout", "combined"]
    c["machine_learning"].update(trees=p["trees"], model="ridge", search_values=[0.1, 1, 10])
    c["garch"].update(simulation_paths=1000 * (level + 1), horizon=10 + level * 5)
    c["portfolio"]["frontier_points"] = 20 + level * 10
    c["validation"].update(blocks=8 + 2 * min(level, 4), max_splits=100 + level * 100)
    if level:
        c["technical"].update(sma=[10, 20, 50, 100, 200], ema=[8, 12, 26, 50])
        c["advanced"].update(fast_windows=[5, 10, 20], slow_windows=[40, 60, 100])
        c["machine_learning"]["search_values"] = [0.1, 0.3, 1, 3, 10, 30]
        c["volatility_forecast"].update(train=252 + level * 30, test=63 + level * 21,
                                         refit=max(1, 21 - level * 3))
        c["validation"].update(fast_windows=[5, 10, 20, 30],
                                slow_windows=[40, 60, 100, 150])
    if level >= 3:
        c["advanced"].update(fast_windows=[5, 10, 15, 20, 30],
                             slow_windows=[40, 60, 80, 120, 160, 200])
        c["machine_learning"]["search_values"] = [0.01, 0.1, 0.3, 1, 3, 10, 30, 100]
        c["machine_learning"]["test"] = max(5, 21 - level * 2)
    return merge_config(c)


def trial_spec(index, config, n):
    """Diseños distintos y deterministas, con cobertura inicial de familias de modelos."""
    rng = random.Random((config["seed"] or 0) + index * 104729)
    initial = [
        ("machine_learning", {"model": "random_forest", "search_values": [3, 6]}),
        ("machine_learning", {"model": "hist_gradient_boosting", "search_values": [3, 6]}),
        ("garch", {"variant": "garch", "o": 1, "distribution": "t"}),
        ("garch", {"variant": "egarch", "o": 1, "distribution": "skewt"}),
        ("volatility_forecast", {"model": "ewma"}),
        ("volatility_forecast", {"model": "historical"}),
        ("portfolio", {"objective": "min_vol"}),
        ("monte_carlo", {"block_size": 5}),
    ]
    if index < len(initial):
        return initial[index]
    module = MODULES[(index - len(initial)) % len(MODULES)]
    days = max(30, n)
    lookback = rng.randint(min(max(90, days * 2 // 3), days), days)
    window = {"start": None, "end": None, "lookback": lookback}
    r = lambda a, b: round(rng.uniform(a, b), 5)
    if module == "historical":
        changes = {"risk_free_rate": r(0, .06)}
    elif module == "technical":
        fast = rng.randint(5, 35)
        changes = {"rsi_period": rng.randint(5, 30), "sma": [fast, fast * 3, fast * 6],
                   "bollinger_std": r(1.5, 3), "atr_period": rng.randint(7, 30),
                   "regime_vol_threshold": r(.12, .5)}
    elif module == "fundamental":
        terminal = r(.005, .04)
        changes = {"dcf": {"growth": r(-.02, .15), "wacc": terminal + r(.025, .14),
                           "terminal_growth": terminal, "horizon": rng.randint(3, 12)}}
    elif module == "backtest":
        fast = rng.randint(3, 40)
        changes = {"fast": fast, "slow": fast + rng.randint(10, 100),
                   "rsi_period": rng.randint(5, 30), "slippage_bps": r(0, 30),
                   "stop_loss": r(.03, .3), "take_profit": r(.05, .6),
                   "strategies": ["buy_hold", "sma", "rsi", "macd", "momentum",
                                  "mean_reversion", "breakout", "combined"]}
    elif module == "monte_carlo":
        changes = {"simulations": config[module]["simulations"], "block_size": rng.randint(1, min(30, days - 1)),
                   "confidence": r(.90, .995), "student_df": r(3, 20)}
    elif module == "portfolio":
        changes = {"objective": rng.choice(["min_vol", "max_sharpe"]),
                   "risk_free_rate": r(0, .06), "frontier_points": rng.randint(10, 60)}
    elif module == "advanced":
        fast = rng.randint(3, 25)
        changes = {"train": min(days - 5, rng.randint(max(30, days // 3), max(31, days * 3 // 4))),
                   "test": rng.randint(10, min(60, max(10, days // 5))),
                   "fast_windows": [fast], "slow_windows": [fast + rng.randint(5, 40)]}
    elif module == "factor":
        changes = {"test_fraction": r(.1, .4), "hac_lags": rng.randint(0, 20)}
    elif module == "regression":
        changes = {"lags": rng.randint(1, 20), "test_fraction": r(.1, .4), "hac_lags": rng.randint(0, 15)}
    elif module == "garch":
        changes = {"variant": rng.choice(["garch", "egarch"]), "p": rng.randint(1, 2),
                   "q": rng.randint(1, 2), "o": rng.randint(0, 1),
                   "distribution": rng.choice(["normal", "t", "skewt"]), "horizon": rng.randint(3, 30)}
    elif module == "machine_learning":
        model = rng.choice(["ridge", "random_forest", "hist_gradient_boosting"])
        changes = {"model": model, "target": rng.choice(["return", "volatility"]),
                   "horizon": rng.choice([1, 3, 5, 10, 21]), "lags": rng.randint(3, 30),
                   "train": min(days - 25, rng.randint(max(40, days // 3), max(41, days * 2 // 3))),
                   "test": rng.choice([10, 21, 42, 63]),
                   "search_values": ([r(.01, 2), r(3, 30)] if model == "ridge" else
                                     [rng.randint(2, 5), rng.randint(6, 12)])}
    elif module == "volatility_forecast":
        changes = {"model": rng.choice(["garch", "ewma", "historical"]),
                   "train": min(days - 5, rng.randint(max(30, days // 3), max(31, days * 2 // 3))),
                   "test": rng.randint(5, min(63, max(5, days // 5))),
                   "refit": rng.randint(1, 21), "ewma_lambda": r(.85, .99)}
    else:
        fast = rng.randint(3, 25)
        changes = {"blocks": rng.choice([4, 6, 8, 10]), "max_splits": rng.choice([20, 50, 100, 200]),
                   "fast_windows": [fast, fast + 1], "slow_windows": [fast + rng.randint(5, 45)]}
    if module == "machine_learning":
        changes["horizon"] = min(changes["horizon"], max(1, lookback // 30))
        changes["train"] = max(20, min(changes["train"],
            lookback - changes["lags"] - 2 * changes["horizon"] - 12))
    if module == "advanced":
        changes["train"] = min(changes["train"], lookback - changes["test"] - 2)
    if module == "volatility_forecast":
        changes["test"] = min(changes["test"], max(5, lookback // 4))
        changes["train"] = min(changes["train"], lookback - changes["test"] - 2)
    # Los fundamentales son una instantánea sin ventana temporal.
    if module != "fundamental":
        changes["window"] = window
    return module, changes


def study_tables(module, changes, config, data):
    """Ejecuta un estudio y devuelve únicamente tablas de resultados compactas."""
    import numpy as np
    import pandas as pd
    import quantitative_engines as e
    import advanced_models as a
    from complete_analysis import select_window

    c = copy.deepcopy(config)
    section = c[module]
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(section.get(key), dict):
            section[key].update(value)
        else:
            section[key] = value
    c = merge_config(c)
    section = c[module]
    days = c["historical"]["trading_days"]
    if module == "fundamental":
        return {"resumen": e.fundamental(section["assets"], section, c["data"]["tickers"])}
    frames = {t: select_window(f, section["window"]) for t, f in data.items()}
    prices = pd.concat({t: f.Close for t, f in frames.items()}, axis=1).sort_index()
    common = select_window(prices.dropna(), section["window"])
    if module == "historical":
        out = e.historical(prices, section)
        return {"resumen": out["resumen"]}
    if module == "technical":
        return {t: e.technical(f, section, days).tail(1) for t, f in frames.items()}
    if module == "backtest":
        rows = []
        for ticker, f in frames.items():
            for strategy in section["strategies"]:
                sig = e.strategy_signal(f.Close, strategy, section)
                _, metrics = e.simulate_strategy(f.Close, sig, section, days, 0 if strategy == "buy_hold" else 1)
                rows.append({"ticker": ticker, "estrategia": strategy, **metrics})
        return {"resumen": pd.DataFrame(rows)}
    if module == "monte_carlo":
        return {"resumen": e.monte_carlo(common, section)}
    if module == "portfolio":
        result = e.portfolio(common, section, days)
        return {k: result[k] for k in ("metricas", "pesos")}
    if module == "advanced":
        return {t: e.walk_forward(f.Close, section, c["backtest"], days).describe(include="all")
                for t, f in frames.items()}
    if module == "factor":
        result = a.factor_models(common, section, days)
    elif module == "regression":
        result = a.lagged_regressions(prices, section)
    elif module == "garch":
        result = a.garch_analysis(prices, section, days)
    elif module == "machine_learning":
        result = a.machine_learning(prices, section, days)
    elif module == "volatility_forecast":
        result = a.volatility_forecast(prices, section, c["garch"], days)
    else:
        result = a.overfitting_validation(prices, section, c["backtest"], days)
    suffixes = ("_metricas", "_coeficientes", "_ajuste", "_resumen", "_parametros")
    return {k: v for k, v in result.items() if k.endswith(suffixes)}


def run_studies(folder: Path, config: dict, data: dict, baseline_seconds=0.0):
    """Ejecuta estudios hasta el presupuesto o límite de pruebas, con puntos de control."""
    config = merge_config(config)
    p = PROFILES[config["profile"]]
    budget = config["study"]["budget_minutes"]
    limit = config["study"]["max_trials"] or p["trials"]
    journal = folder / "studies.jsonl"
    records = []
    if journal.exists():
        lines = journal.read_text(encoding="utf-8").splitlines()
        for line in lines:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                break
        # Recupera una última línea incompleta después de una interrupción.
        journal.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    else:
        journal.touch()
    seen = {r["signature"] for r in records}
    enabled = set(config["modules"])
    failures, disabled = {}, {}
    def track(record):
        module = record["module"]
        if record["status"] == "ok":
            failures[module] = 0
        else:
            failures[module] = failures.get(module, 0) + 1
            if failures[module] >= 5:
                disabled[module] = record.get("error", "Errores repetidos")
    for record in records:
        track(record)
    elapsed_prior = baseline_seconds + sum(r["seconds"] for r in records)
    start = time.monotonic()
    n = min(len(f) for f in data.values())
    index = records[-1]["index"] + 1 if records else 0
    attempts = 0
    while len(records) < limit and (budget is None or elapsed_prior + time.monotonic() - start < budget * 60):
        if not enabled.difference(disabled):
            break
        if attempts >= max(10000, limit * 100):
            print("Se agotaron los diseños distintos disponibles.", flush=True)
            break
        module, changes = trial_spec(index, config, n)
        signature = json.dumps([module, changes], sort_keys=True, ensure_ascii=False)
        trial_index = index
        index += 1
        attempts += 1
        if module not in enabled or module in disabled or signature in seen:
            continue
        tick = time.monotonic()
        record = {"index": trial_index, "module": module, "changes": changes, "signature": signature}
        try:
            tables = study_tables(module, changes, config, data)
            record["tables"] = {name: json.loads(table.head(200).to_json(orient="table", date_format="iso"))
                                for name, table in tables.items()}
            record["status"] = "ok"
        except (ValueError, ArithmeticError, OSError, ImportError, RuntimeError, TypeError) as exc:
            record["status"] = "error"
            record["error"] = str(exc)
        record["seconds"] = time.monotonic() - tick
        records.append(record)
        seen.add(signature)
        track(record)
        if module in disabled:
            print(f"Se suspenden estudios de {module} tras cinco errores seguidos: {disabled[module]}", flush=True)
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
        elapsed = elapsed_prior + time.monotonic() - start
        print(f"Estudio {len(records)}/{limit} · {module} · {record['status']} · {elapsed/60:.1f} min", flush=True)
    elapsed = elapsed_prior + time.monotonic() - start
    manifest = {"profile": config["profile"], "seed": config["seed"], "budget_minutes": budget,
                "max_trials": limit, "trials": len(records), "successful": sum(r["status"] == "ok" for r in records),
                "failed": sum(r["status"] != "ok" for r in records),
                "disabled_modules": disabled,
                "elapsed_seconds": elapsed, "baseline_seconds": baseline_seconds,
                "stop_reason": ("trial_limit" if len(records) >= limit else
                                "time_budget" if budget is not None and elapsed >= budget * 60 else "design_limit")}
    (folder / "study_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (folder / "studies_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["index", "module", "status", "seconds", "changes", "table", "row"])
        for record in records:
            for name, table in record.get("tables", {}).items():
                for row in table["data"]:
                    writer.writerow([record["index"], record["module"], record["status"], record["seconds"],
                                     json.dumps(record["changes"], ensure_ascii=False), name,
                                     json.dumps(row, ensure_ascii=False)])
            if record["status"] != "ok":
                writer.writerow([record["index"], record["module"], record["status"], record["seconds"],
                                 json.dumps(record["changes"]), "", record.get("error", "")])
    report = ("<!doctype html><meta charset='utf-8'><h1>Estudios de profundidad</h1><pre>" +
              html.escape(json.dumps(manifest, indent=2, ensure_ascii=False)) +
              "</pre><p><a href='studies_summary.csv'>Resumen CSV</a> · "
              "<a href='studies.jsonl'>Resultados completos</a> · <a href='report.html'>Análisis base</a></p>")
    (folder / "studies_report.html").write_text(report, encoding="utf-8")
    if (folder / "tickers").is_dir():
        from comparison_reports import add_study_summaries
        add_study_summaries(folder, records, config["data"]["tickers"])
    report_path = folder / "report.html"
    if report_path.exists():
        content = report_path.read_text(encoding="utf-8")
        if "studies_report.html" not in content:
            content = content.replace("<h1>Análisis cuantitativo completo</h1>",
                "<h1>Análisis cuantitativo completo</h1><p><a href='studies_report.html'>Estudios de profundidad</a></p>")
            report_path.write_text(content, encoding="utf-8")
    return manifest


def run_profile(config, load_data, run):
    print("Cargando datos para el análisis completo...", flush=True)
    data = load_data(config)
    print("Iniciando análisis base. El presupuesto incluye el cálculo base y los estudios.", flush=True)
    started = time.monotonic()
    folder = run(config, data, progress=True)
    baseline = time.monotonic() - started
    snapshot = json.loads((folder / "replay.json").read_text(encoding="utf-8"))
    (folder / "study_config.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / "study_state.json").write_text(json.dumps({"baseline_seconds": baseline}, indent=2), encoding="utf-8")
    run_studies(folder, snapshot, data, baseline)
    return folder
