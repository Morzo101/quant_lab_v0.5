#!/usr/bin/env python3
"""Análisis cuantitativo modular desde la terminal."""

from __future__ import annotations

import argparse
import copy
import html
import json
import re
import shutil
import sys
import time
import uuid
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

import quantitative_engines as engines
from quantitative_config import (DEPTHS, MODULES, PERIODS, default_config, load_config,
                                 merge_config, save_config)


def clean_frame(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    frame = frame.copy()
    if "Date" in frame.columns:
        frame.index = pd.to_datetime(frame.pop("Date"), errors="raise")
    elif not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"{ticker}: falta la columna Date.")
    frame.index = pd.to_datetime(frame.index, utc=True).tz_convert(None).normalize()
    frame = frame.sort_index()
    if frame.index.has_duplicates:
        raise ValueError(f"{ticker}: hay fechas duplicadas.")
    if "Close" not in frame:
        raise ValueError(f"{ticker}: falta Close.")
    cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in frame]
    frame = frame[cols].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy(dtype=float)).all() or (frame["Close"] <= 0).any():
        raise ValueError(f"{ticker}: hay valores no finitos o cierres no positivos.")
    if ("High" in frame) != ("Low" in frame):
        raise ValueError(f"{ticker}: High y Low deben aparecer juntos.")
    if "High" in frame and ((frame["High"] < frame["Low"]) | (frame["Low"] <= 0)).any():
        raise ValueError(f"{ticker}: rango High/Low no válido.")
    if "Volume" in frame and (frame["Volume"] < 0).any():
        raise ValueError(f"{ticker}: volumen negativo.")
    if len(frame) < 3:
        raise ValueError(f"{ticker}: se necesitan al menos tres sesiones.")
    frame.index.name = "Date"
    return frame


def load_data(c: dict) -> dict[str, pd.DataFrame]:
    d = c["data"]
    tickers = d["tickers"]
    if any(not re.fullmatch(r"[A-Z0-9^=._-]+", t) or t in (".", "..") for t in tickers):
        raise ValueError("Símbolo no válido para la fuente de datos.")
    result = {}
    if d["source"] == "csv":
        path = Path(d["path"]).expanduser()
        if path.is_dir():
            for ticker in tickers:
                result[ticker] = clean_frame(pd.read_csv(path / f"{ticker}.csv"), ticker)
        else:
            wide = pd.read_csv(path)
            if "Date" not in wide:
                raise ValueError("El CSV de precios debe contener Date y columnas por ticker.")
            for ticker in tickers:
                if ticker not in wide:
                    raise ValueError(f"Falta {ticker} en el CSV.")
                result[ticker] = clean_frame(wide[["Date", ticker]].rename(columns={ticker: "Close"}), ticker)
    else:
        import yfinance as yf
        for ticker in tickers:
            kwargs = {"auto_adjust": True, "progress": False, "threads": False}
            if d["start"]:
                kwargs["start"] = d["start"]
                if d["end"]:
                    kwargs["end"] = (pd.Timestamp(d["end"]) + pd.Timedelta(days=1)).date().isoformat()
            else:
                kwargs["period"] = d["period"]
            frame = yf.download(ticker, **kwargs)
            if isinstance(frame.columns, pd.MultiIndex):
                frame.columns = frame.columns.get_level_values(0)
            if frame.empty:
                raise ValueError(f"No se descargaron datos para {ticker}.")
            # Yahoo puede devolver filas vacías para sesiones sin cotización.
            frame = frame.dropna(subset=["Close"])
            result[ticker] = clean_frame(frame, ticker)
    if d["source"] == "csv":
        if d["start"]:
            start = pd.Timestamp(d["start"])
        elif d["period"] != "max":
            last = max(f.index.max() for f in result.values())
            period = d["period"]
            n = int(period[:-2] if period.endswith("mo") else period[:-1])
            start = last - (pd.DateOffset(months=n) if period.endswith("mo") else pd.DateOffset(years=n))
        else:
            start = None
        for ticker, frame in result.items():
            if start is not None:
                frame = frame.loc[frame.index >= start]
            if d["end"]:
                frame = frame.loc[frame.index <= pd.Timestamp(d["end"])]
            result[ticker] = clean_frame(frame, ticker)
    return result


def select_window(frame: pd.DataFrame, window: dict, allow_short: bool = False) -> pd.DataFrame:
    """Recorta cada módulo a las fechas solicitadas dentro de los datos descargados."""
    if window["start"]:
        frame = frame.loc[frame.index >= pd.Timestamp(window["start"])]
    if window["end"]:
        frame = frame.loc[frame.index <= pd.Timestamp(window["end"])]
    if window["lookback"]:
        frame = frame.tail(window["lookback"])
    if len(frame) < 3 and not allow_short:
        raise ValueError("La ventana del módulo contiene menos de tres sesiones.")
    return frame


def per_asset(prices: pd.DataFrame, calculate, issues: list[str]) -> dict[str, pd.DataFrame]:
    """Conserva resultados de los activos válidos si otro ajuste falla."""
    outputs = {}
    for ticker in prices:
        try:
            outputs.update(calculate(prices[[ticker]].dropna()))
        except (ValueError, ArithmeticError, OSError, ImportError) as exc:
            issues.append(f"{ticker}: {exc}")
    return outputs


def write_report(folder: Path, statuses: dict, tables: dict, config: dict,
                 charts: list[str], quality: dict) -> None:
    pieces = ["<!doctype html><html lang='es'><meta charset='utf-8'>",
              "<title>Análisis cuantitativo</title><style>body{font:15px system-ui;margin:2rem;"
              "color:#172335}table{border-collapse:collapse;display:block;overflow:auto}"
              "td,th{padding:.35rem .65rem;border:1px solid #ccd3db}h2{margin-top:2rem}"
              "pre{white-space:pre-wrap}img{max-width:100%}</style>",
              "<h1>Análisis cuantitativo completo</h1>",
              "<p><a href='comparison.html'>Comparación general, informes por ticker y parejas</a></p>",
              "<p>Resultados educativos. Las estimaciones dependen de los datos y supuestos.</p>",
              "<h2>Estado de los módulos</h2><pre>" +
              html.escape(json.dumps(statuses, ensure_ascii=False, indent=2)) + "</pre>"]
    pieces.append("<h2>Datos utilizados</h2><pre>" +
                  html.escape(json.dumps(quality, ensure_ascii=False, indent=2)) + "</pre>")
    pending = list(charts)
    for chart in charts:
        if chart.startswith(("technical_chart_", "bollinger_chart_", "backtest_chart_", "mc_")):
            continue
        pieces.append("<img alt='" + html.escape(chart, quote=True) + "' src='" +
                      html.escape(chart, quote=True) + "'>")
        pending.remove(chart)
    for name, table in tables.items():
        pieces.append("<h2>" + html.escape(name) + "</h2><p><a href='" +
                      html.escape(name + ".csv", quote=True) + "'>CSV completo</a></p>")
        for chart in pending[:]:
            target = ("monte_carlo_resumen" if chart.startswith("mc_") else
                      "backtest_resumen" if chart.startswith("backtest_chart_") else None)
            if target is None and chart.startswith(("technical_chart_", "bollinger_chart_")):
                index = int(Path(chart).stem.split("_")[-1]) - 1
                target = "technical_" + config["data"]["tickers"][index]
            if name == target:
                pieces.append("<img alt='" + html.escape(chart, quote=True) + "' src='" +
                              html.escape(chart, quote=True) + "'>")
                pending.remove(chart)
        pieces.append(table.head(30).to_html(escape=True, float_format=lambda x: f"{x:.5g}"))
    for chart in pending:
        pieces.append("<img alt='" + html.escape(chart, quote=True) + "' src='" +
                      html.escape(chart, quote=True) + "'>")
    pieces.append("<h2>Configuración</h2><pre>" +
                  html.escape(json.dumps(config, ensure_ascii=False, indent=2)) + "</pre></html>")
    (folder / "report.html").write_text("\n".join(pieces), encoding="utf-8")


def save_charts(folder: Path, common: pd.DataFrame, tables: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    charts = []
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(folder / name, dpi=140)
        plt.close(fig)
        charts.append(name)

    if "historical_resumen" in tables and len(common):
        fig, ax = plt.subplots(figsize=(10, 4))
        (common / common.iloc[0] * 100).plot(ax=ax, title="Precios normalizados", ylabel="Base 100")
        save(fig, "historical.png")
    if "portfolio_frontera" in tables:
        frontier = tables["portfolio_frontera"]
        valid = frontier.loc[frontier["estado"] == "ok"]
        if not valid.empty:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(valid["volatilidad"], valid["retorno"], marker=".")
            ax.set(xlabel="Volatilidad anual", ylabel="Retorno anual", title="Frontera eficiente")
            save(fig, "portfolio.png")
    if "portfolio_pesos" in tables:
        fig, ax = plt.subplots(figsize=(9, 4))
        tables["portfolio_pesos"].mul(100).plot.bar(ax=ax, ylabel="Peso (%)",
                                                    title="Comparación de asignaciones")
        save(fig, "portfolio_allocations.png")
    if "portfolio_correlacion" in tables:
        matrix = tables["portfolio_correlacion"]
        fig, ax = plt.subplots(figsize=(6, 5))
        image = ax.imshow(matrix.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(matrix.index)), matrix.index)
        fig.colorbar(image, ax=ax, label="Correlación")
        save(fig, "portfolio_correlation.png")
    if "monte_carlo_histograma" in tables:
        hist = tables["monte_carlo_histograma"]
        first = hist.iloc[0]
        selected = hist[(hist["activo"] == first["activo"]) & (hist["modelo"] == first["modelo"]) &
                        (hist["horizonte_sesiones"] == first["horizonte_sesiones"])]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(selected["limite_inferior"], selected["frecuencia"],
               width=selected["limite_superior"] - selected["limite_inferior"], align="edge")
        ax.set(xlabel="Retorno simulado", ylabel="Frecuencia",
               title=f"Monte Carlo · {first['activo']} · {first['modelo']}")
        save(fig, "monte_carlo.png")
    for prefix, columns, filename, title in (
        ("machine_learning_", ["real", "estimado", "referencia"], "machine_learning.png",
         "Predicciones fuera de muestra"),
        ("volatility_forecast_", ["segundo_momento", "realizado"], "volatility_forecast.png",
         "Validación de volatilidad"),
    ):
        for name, table in tables.items():
            if name.startswith(prefix) and name.endswith("_predicciones") and set(columns).issubset(table):
                fig, ax = plt.subplots(figsize=(10, 4))
                table[columns].plot(ax=ax, title=title)
                save(fig, filename)
                break
    for name, table in tables.items():
        if name.startswith("validation_") and name.endswith("_particiones") and "logit" in table:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.hist(table["logit"], bins=15)
            ax.axvline(0, color="red", linestyle="--")
            ax.set(xlabel="Logit del rango fuera de muestra", ylabel="Particiones",
                   title="Diagnóstico CSCV")
            save(fig, "validation.png")
            break
    return charts


def run(config: dict, data: dict[str, pd.DataFrame] | None = None, progress: bool = False) -> Path:
    config = merge_config(config)
    fundamental_only = config["modules"] == ["fundamental"]
    data = ({} if fundamental_only else load_data(config)) if data is None else data
    prices = (pd.concat({t: f["Close"] for t, f in data.items()}, axis=1).sort_index()
              if data else pd.DataFrame())
    common = prices.dropna(how="any")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = Path(config["output"]) / f"{stamp}_{uuid.uuid4().hex[:8]}"
    folder.mkdir(parents=True, exist_ok=False)
    save_config(config, folder / "config.json")
    environment = {"python": sys.version, "packages": {}}
    for package in ("numpy", "pandas", "scipy", "matplotlib", "yfinance",
                    "statsmodels", "arch", "scikit-learn"):
        try:
            environment["packages"][package] = version(package)
        except PackageNotFoundError:
            environment["packages"][package] = None
    (folder / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    if "factor" in config["modules"] and config["factor"]["source"] == "csv":
        factor_path = Path(config["factor"]["path"]).expanduser()
        if factor_path.is_file():
            inputs = folder / "inputs"
            inputs.mkdir()
            shutil.copyfile(factor_path, inputs / "factors.csv")
    data_dir = folder / "data"
    data_dir.mkdir()
    replay = copy.deepcopy(config)
    replay["data"].update(source="csv", path=str(data_dir.resolve()))
    if (folder / "inputs" / "factors.csv").exists():
        replay["factor"]["path"] = str((folder / "inputs" / "factors.csv").resolve())
    quality = {"sesiones_comunes": len(common), "activos": {}}
    for ticker, frame in data.items():
        frame.to_csv(data_dir / f"{ticker}.csv")
        quality["activos"][ticker] = {
            "inicio": str(frame.index.min().date()), "fin": str(frame.index.max().date()),
            "sesiones": len(frame),
            "sin_columnas": [c for c in ("High", "Low", "Volume") if c not in frame],
        }
    (folder / "data_quality.json").write_text(
        json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    statuses, tables = {}, {}
    days = config["historical"]["trading_days"]
    for module in config["modules"]:
        started = time.monotonic()
        if progress:
            print(f"Analizando {module}...", flush=True)
        try:
            issues = []
            if module != "fundamental":
                window = config[module]["window"]
                module_data = {t: select_window(f, window) for t, f in data.items()}
                module_prices = pd.concat({t: f["Close"] for t, f in module_data.items()},
                                          axis=1).sort_index()
                module_common = select_window(common, window,
                                              allow_short=module not in ("monte_carlo", "portfolio", "factor"))
            if module == "historical":
                outputs = engines.historical(module_prices, config[module])
                if len(module_common) >= 3:
                    weights = config[module]["weights"] or [1 / len(module_common.columns)] * len(module_common.columns)
                    wealth = (module_common / module_common.iloc[0]).dot(weights).rename("CARTERA")
                    outputs["cartera"] = engines.historical(wealth.to_frame(), config[module])["resumen"]
            elif module == "technical":
                outputs = {t: engines.technical(f, config[module], days) for t, f in module_data.items()}
            elif module == "fundamental":
                assets = {t: dict(a) for t, a in config[module]["assets"].items()}
                provenance = None
                source = config[module]["source"]
                if source == "auto":
                    source = ("yahoo" if config["data"]["source"] == "yahoo" and
                              any(t not in assets for t in config["data"]["tickers"]) else "manual")
                if source == "yahoo":
                    from fundamental_data import yahoo_fundamentals
                    assets, provenance = yahoo_fundamentals(config["data"]["tickers"], assets)
                    for row in provenance.to_dict("records"):
                        if pd.notna(row.get("error")):
                            issues.append(f"{row['ticker']}: {row['error']}")
                else:
                    for ticker, frame in data.items():
                        if ticker in assets:
                            assets[ticker].setdefault("price", float(frame["Close"].iloc[-1]))
                outputs = {"resumen": engines.fundamental(assets, config[module], config["data"]["tickers"])}
                replay["fundamental"].update(source="manual", assets=assets)
                if provenance is not None:
                    outputs["fuentes"] = provenance
            elif module == "backtest":
                rows, outputs = [], {}
                for ticker, frame in module_data.items():
                    p = frame["Close"]
                    for strategy in config[module]["strategies"]:
                        try:
                            sig = engines.strategy_signal(p, strategy, config[module])
                            lag = 0 if strategy == "buy_hold" else 1
                            curve, metrics = engines.simulate_strategy(p, sig, config[module], days, lag)
                            benchmark_prices = p.loc[curve.index]
                            benchmark, bm = engines.simulate_strategy(
                                benchmark_prices, pd.Series(1.0, index=benchmark_prices.index),
                                {**config[module], "exposure": 1.0, "stop_loss": None,
                                 "take_profit": None}, days, 0)
                            outputs[f"{ticker}_{strategy}"] = curve.join(
                                benchmark["equity"].rename("equity_buy_hold"))
                            rows.append({"ticker": ticker, "estrategia": strategy,
                                         "inicio": str(curve.index[0]), "fin": str(curve.index[-1]),
                                         **metrics, "retorno_buy_hold": bm["retorno_neto"]})
                        except ValueError as exc:
                            issues.append(f"{ticker}/{strategy}: {exc}")
                            rows.append({"ticker": ticker, "estrategia": strategy, "error": str(exc)})
                    from strategy_lab import evaluate_lab
                    try:
                        lab = evaluate_lab(p, config[module], config["advanced"], days)
                        for label, table in lab.items():
                            outputs[f"{ticker}_laboratorio_{label}"] = table
                    except ValueError as exc:
                        outputs[f"{ticker}_laboratorio_aviso"] = pd.DataFrame([{"aviso": str(exc)}])
                outputs = {"resumen": pd.DataFrame(rows), **outputs}
            elif module == "monte_carlo":
                summary, histogram = engines.monte_carlo(module_common, config[module], include_histogram=True)
                outputs = {"resumen": summary, "histograma": histogram}
            elif module == "portfolio":
                outputs = engines.portfolio(module_common, config[module], days)
            elif module == "advanced":
                outputs = {t: engines.walk_forward(f["Close"], config["advanced"], config["backtest"], days)
                           for t, f in module_data.items()}
            else:
                import advanced_models as models
                if module == "factor":
                    outputs = models.factor_models(module_common, config[module], days)
                elif module == "regression":
                    outputs = models.lagged_regressions(module_prices, config[module])
                elif module == "garch":
                    outputs = per_asset(module_prices,
                        lambda p: models.garch_analysis(p, config[module], days), issues)
                elif module == "machine_learning":
                    outputs = per_asset(module_prices,
                        lambda p: models.machine_learning(p, config[module], days), issues)
                elif module == "volatility_forecast":
                    outputs = per_asset(module_prices, lambda p: models.volatility_forecast(
                        p, config[module], config["garch"], days), issues)
                elif module == "validation":
                    outputs = per_asset(module_prices, lambda p: models.overfitting_validation(
                        p, config[module], config["backtest"], days), issues)
            for label, table in outputs.items():
                name = f"{module}_{label}"
                table.to_csv(folder / f"{name}.csv")
                tables[name] = table
            statuses[module] = "parcial: " + "; ".join(issues) if issues else "completado"
            if module == "fundamental":
                missing = [t for t in config["data"]["tickers"] if t not in assets]
                if missing:
                    statuses[module] = "sin datos fundamentales: " + ", ".join(missing)
            if module == "technical":
                missing = [t for t, f in data.items() if not {"High", "Low", "Volume"}.issubset(f.columns)]
                if missing:
                    statuses[module] = "parcial: ATR o volumen no disponibles para " + ", ".join(missing)
        except (ValueError, ArithmeticError, OSError, ImportError) as exc:
            statuses[module] = f"error: {exc}"
        if progress:
            print(f"  {statuses[module]} · {time.monotonic() - started:.1f} s", flush=True)
    (folder / "status.json").write_text(json.dumps(statuses, ensure_ascii=False, indent=2), encoding="utf-8")
    save_config(replay, folder / "replay.json")
    charts = save_charts(folder, common, tables)
    from report_charts import make_report_charts
    mc_prices = None
    if "monte_carlo_resumen" in tables:
        mc_prices = select_window(common, config["monte_carlo"]["window"])
    report_images = make_report_charts(folder, tables, config, mc_prices)
    charts.extend(name for entries in report_images.values() for name, _ in entries)
    write_report(folder, statuses, tables, config, charts, quality)
    from comparison_reports import write_comparison_reports
    write_comparison_reports(folder, data, tables, config, report_images)
    return folder


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Configuración JSON parcial o completa")
    parser.add_argument("--init-config", type=Path, help="Guardar configuración predeterminada y salir")
    parser.add_argument("--save-config", type=Path, help="Guardar configuración efectiva antes de ejecutar")
    parser.add_argument("--modules", nargs="+", choices=MODULES)
    parser.add_argument("--level", choices=("basic", "advanced", "research"))
    parser.add_argument("--profile", choices=DEPTHS, help="Profundidad del análisis completo")
    parser.add_argument("--seed", type=int, help="Semilla común de los modelos")
    parser.add_argument("--budget-minutes", type=float, help="Presupuesto orientativo de estudios")
    parser.add_argument("--max-trials", type=int, help="Límite de estudios adicionales")
    parser.add_argument("--baseline-only", action="store_true", help="Ejecutar solo el análisis base")
    parser.add_argument("--resume-studies", type=Path, help="Continuar estudios en una carpeta de resultados")
    parser.add_argument("--tickers", nargs="+")
    parser.add_argument("--period", choices=PERIODS)
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--csv", type=Path, help="CSV ancho o directorio con un CSV OHLCV por ticker")
    parser.add_argument("--factor-csv", type=Path, help="CSV de rendimientos factoriales diarios")
    parser.add_argument("--output")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        if args.resume_studies:
            from depth_profiles import run_studies
            folder = args.resume_studies
            config = load_config(folder / "study_config.json")
            state = json.loads((folder / "study_state.json").read_text(encoding="utf-8"))
            if args.seed is not None or args.profile or args.config:
                raise ValueError("Para reanudar, conserva la configuración y semilla originales.")
            if args.budget_minutes is not None:
                config["study"]["budget_minutes"] = args.budget_minutes
            if args.max_trials is not None:
                config["study"]["max_trials"] = args.max_trials
            config = merge_config(config)
            (folder / "study_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
            manifest = run_studies(folder, config, load_data(config), state["baseline_seconds"])
            print(f"Estudios guardados en {folder} · {manifest['trials']} pruebas")
            return 0
        if args.init_config:
            save_config(default_config(args.level or "basic"), args.init_config)
            print(f"Configuración guardada en {args.init_config}")
            return 0
        config = load_config(args.config) if args.config else default_config(args.level or "basic")
        if args.profile:
            from depth_profiles import profile_config
            config = profile_config(args.profile, args.seed if args.seed is not None else
                                    (config["seed"] if config["seed"] is not None else 42), config)
        if args.seed is not None:
            config["seed"] = args.seed
        if args.budget_minutes is not None:
            config["study"]["budget_minutes"] = args.budget_minutes
        if args.max_trials is not None:
            config["study"]["max_trials"] = args.max_trials
        if args.level:
            config["level"] = args.level
        if args.modules:
            config["modules"] = args.modules
        for key in ("tickers", "period", "start", "end"):
            value = getattr(args, key)
            if value is not None:
                config["data"][key] = value
        if args.csv:
            config["data"].update(source="csv", path=str(args.csv))
        if args.factor_csv:
            config["factor"].update(source="csv", path=str(args.factor_csv))
        if args.output:
            config["output"] = args.output
        config = merge_config(config)
        if args.save_config:
            save_config(config, args.save_config)
        if config["profile"] and not args.baseline_only:
            from depth_profiles import run_profile
            folder = run_profile(config, load_data, run)
        else:
            folder = run(config)
        print(f"Informe: {folder / 'report.html'}")
        print(f"Comparación e informes por ticker: {folder / 'comparison.html'}")
        statuses = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        for module, status in statuses.items():
            print(f"  {module}: {status}")
        return int(any(s.startswith(("error:", "parcial:", "sin datos fundamentales")) for s in statuses.values()))
    except (ValueError, OSError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
