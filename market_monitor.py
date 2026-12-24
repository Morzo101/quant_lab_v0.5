#!/usr/bin/env python3
"""Monitor informativo de acciones estadounidenses. No envía órdenes."""
import argparse
import io
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from comparison_reports import esc, page, table_html
from report_charts import plotting, save

UTC = timezone.utc
SOURCES = {
    "nasdaq": "https://en.wikipedia.org/wiki/Nasdaq-100",
    "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
}


def market_open(now):
    import exchange_calendars as xcals
    cal = xcals.get_calendar("XNYS")
    return cal.is_open_on_minute(pd.Timestamp(now).floor("min"))


def constituents(url, kind):
    import requests
    response = requests.get(url, headers={"User-Agent": "QuantLab/1.0 research contact: local-user"}, timeout=30)
    response.raise_for_status()
    for table in pd.read_html(io.StringIO(response.text)):
        table.columns = [str(c).strip() for c in table.columns]
        for col in ("Ticker", "Symbol", "Ticker symbol"):
            if col in table and len(table) >= (70 if kind == "nasdaq" else 450):
                symbols = table[col].astype(str).str.strip().str.replace(".", "-", regex=False)
                return sorted({s for s in symbols if s and all(c.isupper() or c.isdigit() or c == "-" for c in s)})
    raise ValueError(f"No se encontró la tabla de {kind}")


def universe(cache, count, refresh=False):
    import yfinance as yf
    file = cache / "universe.json"
    if file.exists() and not refresh:
        stored = json.loads(file.read_text())
        if (stored.get("count") == count and
                datetime.now(UTC) - datetime.fromisoformat(stored["timestamp"]) < timedelta(days=1)):
            return stored
    groups = {k: constituents(url, k) for k, url in SOURCES.items()}
    caps = {}
    def cap(t):
        value = yf.Ticker(t).fast_info["market_cap"]
        return float(value) if value and np.isfinite(value) and value > 0 else None
    symbols = set().union(*map(set, groups.values()))
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(cap, t): t for t in symbols}
        for f in as_completed(futures):
            try:
                value = f.result()
                if value:
                    caps[futures[f]] = value
            except Exception:
                logging.warning("Capitalización no disponible: %s", futures[f])
    # No presentar una clasificación parcial como top 50 completo.
    missing = {k: len(set(v) - caps.keys()) for k, v in groups.items()}
    if any(sum(t in caps for t in v) < count for v in groups.values()):
        raise RuntimeError(f"Capitalizaciones insuficientes {missing}. Reintenta o proporciona un universo verificado.")
    if any(missing.values()):
        logging.warning("Clasificación provisional por capitalizaciones ausentes: %s", missing)
    selected = {k: sorted((t for t in v if t in caps), key=caps.get, reverse=True)[:count]
                for k, v in groups.items()}
    result = {"timestamp": datetime.now(UTC).isoformat(), "groups": selected, "caps": caps,
              "sources": SOURCES, "count": count, "capitalizaciones_ausentes": missing}
    file.write_text(json.dumps(result, indent=2))
    return result


def news_and_target(ticker, now, days, analyzer):
    import yfinance as yf
    stock = yf.Ticker(ticker)
    articles, target = [], None
    try:
        for item in stock.get_news(count=20):
            content = item.get("content", item)
            stamp = content.get("pubDate")
            if not stamp:
                continue
            published = pd.to_datetime(stamp, utc=True, errors="coerce")
            if pd.isna(published) or not pd.Timestamp(now) - pd.Timedelta(days=days) <= published <= pd.Timestamp(now):
                continue
            title = content.get("title", "")
            if title:
                articles.append({"titulo": title, "fecha": published.isoformat(),
                                 "sentimiento": analyzer.polarity_scores(title)["compound"]})
    except Exception as exc:
        logging.warning("Noticias %s: %s", ticker, exc)
    try:
        value = stock.get_analyst_price_targets().get("mean")
        if value and np.isfinite(value) and value > 0:
            target = float(value)
    except Exception as exc:
        logging.warning("Estimación %s: %s", ticker, exc)
    return articles, target


def evaluate(prices, articles, target, risk):
    p = prices.dropna()
    if len(p) < 60 or (p <= 0).any():
        raise ValueError("Histórico insuficiente o inválido")
    r = p.pct_change(fill_method=None).dropna()
    vol = r.std() * np.sqrt(252)
    momentum = p.iloc[-1] / p.iloc[-21] - 1
    sentiment = np.mean([a["sentimiento"] for a in articles]) if articles else np.nan
    upside = target / p.iloc[-1] - 1 if target else np.nan
    # Escalas acotadas y transparentes. Los datos ausentes aportan cero.
    risk_penalty = {"conservador": 1.5, "moderado": 1.0, "agresivo": .5}[risk]
    score = (np.tanh(momentum / .10) + (np.tanh(upside / .30) if pd.notna(upside) else 0)
             + (sentiment if pd.notna(sentiment) else 0) - risk_penalty * vol / .30)
    return {"precio": p.iloc[-1], "fecha_datos": str(p.index[-1]), "volatilidad_anual": vol,
            "momentum_20": momentum, "objetivo_analistas": target, "potencial_objetivo": upside,
            "sentimiento": sentiment, "noticias": len(articles), "puntuacion": score}


def run(args):
    import yfinance as yf
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    now = datetime.now(UTC)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if args.universe_file:
        u = json.loads(Path(args.universe_file).read_text())
    else:
        u = universe(out, args.count, args.refresh_universe)
    tickers = sorted(set(u["groups"]["nasdaq"]) | set(u["groups"]["sp500"]))
    deep = getattr(args, "deep", False)
    raw = yf.download(tickers, period="5y" if deep else "1y", auto_adjust=True, progress=False, threads=6)
    if raw.empty:
        raise RuntimeError("No se pudieron descargar precios.")
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": tickers[0]})
    analyzer = SentimentIntensityAnalyzer()
    rows, news, errors = [], {}, {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        cache_file = out / "news_cache.json"
        cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
        def cached_news(t):
            entry = cache.get(t)
            if (entry and entry.get("news_days") == args.news_days and
                    now - datetime.fromisoformat(entry["timestamp"]) < timedelta(hours=1)):
                cutoff = pd.Timestamp(now) - pd.Timedelta(days=args.news_days)
                return [a for a in entry["articles"] if pd.Timestamp(a["fecha"]) >= cutoff], entry["target"]
            return news_and_target(t, now, args.news_days, analyzer)
        futures = {pool.submit(cached_news, t): t for t in tickers}
        for f in as_completed(futures):
            t = futures[f]
            try:
                articles, target = f.result()
                cache[t] = {"timestamp": now.isoformat(), "articles": articles, "target": target,
                            "news_days": args.news_days}
                news[t] = articles
                if t not in closes:
                    raise ValueError("Sin precios")
                row = evaluate(closes[t], articles, target, args.risk)
                row.update(ticker=t, indices=", ".join(k for k, v in u["groups"].items() if t in v))
                rows.append(row)
            except Exception as exc:
                errors[t] = str(exc)
    cache_file.write_text(json.dumps(cache, ensure_ascii=False))
    if not rows:
        raise RuntimeError("No hay resultados válidos.")
    frame = pd.DataFrame(rows).sort_values("puntuacion", ascending=False)
    details = {}
    if deep:
        from deep_monitor import analyze_asset, interpret
        try:
            benchmark = yf.download("SPY", period="5y", auto_adjust=True, progress=False)["Close"].squeeze()
        except Exception as exc:
            logging.warning("Referencia SPY: %s", exc)
            benchmark = None
        enriched = []
        for i, row in enumerate(frame.to_dict("records"), 1):
            ticker = row["ticker"]
            print(f"Análisis profundo {i}/{len(frame)} · {ticker}", flush=True)
            try:
                metrics, errors = analyze_asset(ticker, closes[ticker], benchmark)
                enriched.append({**row, **metrics})
                details[ticker] = errors
            except Exception as exc:
                details[ticker] = {"analisis": str(exc)}
        if not enriched:
            raise RuntimeError("Ningún análisis profundo pudo completarse.")
        frame = interpret(pd.DataFrame(enriched), args.risk)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    folder = out / stamp
    folder.mkdir(exist_ok=True)
    frame.to_csv(folder / "ranking.csv", index=False)
    (folder / "news.json").write_text(json.dumps(news, ensure_ascii=False, indent=2))
    (folder / "errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2))
    if deep:
        (folder / "model_errors.json").write_text(json.dumps(details, ensure_ascii=False, indent=2))
        try:
            import quantitative_engines as engines
            from quantitative_config import default_config
            chosen = (frame.sort_values("riesgo_relativo") if args.risk == "conservador"
                      else frame).head(5).ticker.tolist()
            cfg = default_config()["portfolio"]
            cfg.update(objective="min_vol" if args.risk == "conservador" else "max_sharpe",
                       max_weight=.5, capital=getattr(args, "capital", 10000.0))
            allocation = engines.portfolio(closes[chosen].dropna(), cfg, 252)
            allocation["recomendacion"].to_csv(folder / "cartera_propuesta.csv")
            allocation["metricas"].to_csv(folder / "cartera_metricas.csv", index=False)
            allocation["frontera"].to_csv(folder / "cartera_frontera.csv", index=False)
            portfolio_html = ("<section><h2>Cartera ilustrativa de cinco valores</h2>"
                              f"<p>Capital de referencia de {cfg['capital']:,.2f} unidades monetarias. "
                              "Se limita cada peso al 50 %. Usa mínima volatilidad en perfil conservador "
                              "y máximo Sharpe en los demás.</p>" +
                              table_html(allocation["recomendacion"]) +
                              table_html(allocation["metricas"]) + "</section>")
        except Exception as exc:
            portfolio_html = f"<p>Cartera no disponible {esc(exc)}</p>"
    plt = plotting()
    fig, ax = plt.subplots(figsize=(10, 5))
    score = "puntuacion_profunda" if deep else "puntuacion"
    top = frame.head(15).iloc[::-1]
    ax.barh(top["ticker"], top[score])
    ax.set_xlabel("Puntuación heurística")
    save(plt, fig, folder / "ranking.png")
    body = (f"<p>Perfil {esc(args.risk)} · {esc(now.isoformat())} · "
            f"{len(frame)}/{len(tickers)} activos evaluados.</p>"
            f"<p>Capitalizaciones ausentes al seleccionar el universo {esc(u.get('capitalizaciones_ausentes', {}))}. "
            "Si faltan datos, la selección puede omitir empresas de mayor tamaño.</p>"
            "<p>La puntuación combina momentum de 20 sesiones, potencial según objetivo de analistas, "
            "sentimiento de titulares en inglés y penalización por volatilidad. Los datos ausentes aportan cero. "
            "Los objetivos suelen tener horizonte distinto del momentum. No constituye una predicción validada.</p>"
            '<img src="ranking.png" alt="Clasificación por puntuación">'
            "<p><a href='ranking.csv'>CSV</a> · <a href='news.json'>Noticias</a> · "
            "<a href='errors.json'>Incidencias</a></p>" + table_html(frame, len(frame)))
    if deep:
        safe = frame.sort_values("riesgo_relativo").head(15)
        potential = frame.dropna(subset=["potencial_21"]).sort_values("potencial_21", ascending=False).head(15)
        safest = safe.iloc[0]
        conclusion = (f"<p>Menor riesgo relativo observado {esc(safest.ticker)} "
                      f"· volatilidad anual {safest.volatilidad_anual:.1%} "
                      f"· caída máxima {safest.drawdown:.1%}.</p>")
        if not potential.empty:
            best = potential.iloc[0]
            conclusion += (f"<p>Mayor retorno previsto a 21 sesiones {esc(best.ticker)} "
                           f"· {best.potencial_21:.1%}. Error RMSE fuera de muestra "
                           f"{best.ml_rmse:.3f} frente a {best.ml_rmse_referencia:.3f} de referencia.</p>")
        else:
            conclusion += "<p>No hay previsiones de retorno disponibles en este ciclo.</p>"
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].barh(safe.ticker[::-1], safe.riesgo_relativo[::-1])
        axes[0].set_title("Menor riesgo relativo")
        axes[1].barh(potential.ticker[::-1], potential.potencial_21[::-1] * 100)
        axes[1].set_title("Mayor retorno previsto a 21 sesiones (%)")
        save(plt, fig, folder / "risk_potential.png")
        body = ("<section><h2>Conclusiones de esta ejecución</h2>" + conclusion + "</section>" +
                portfolio_html + "<section><h2>Interpretación del análisis profundo</h2>"
                "<p>Menor riesgo relativo combina volatilidad histórica, drawdown y GARCH disponible. "
                "La mayor previsión de retorno procede de una regresión Ridge y puede ser errónea. "
                "Revisa el error fuera de muestra frente a la referencia y el sobreajuste antes de decidir.</p>"
                '<img src="risk_potential.png" alt="Riesgo y potencial">'
                "<h3>Menor riesgo relativo</h3>" + table_html(safe[["ticker", "riesgo_relativo",
                "volatilidad_anual", "drawdown", "vol_garch"]] if "vol_garch" in safe else
                safe[["ticker", "riesgo_relativo", "volatilidad_anual", "drawdown"]]) +
                "<h3>Mayor potencial estimado</h3>" + table_html(potential[["ticker", "potencial_21",
                "ml_rmse", "ml_rmse_referencia"]] if "ml_rmse" in potential else potential[["ticker", "potencial_21"]]) +
                "<p><a href='model_errors.json'>Incidencias por modelo</a></p>"
                "<p>La clasificación profunda combina previsión, noticias, riesgo relativo, "
                "validación walk-forward y penalizaciones por datos faltantes y sobreajuste. "
                "Ninguna acción es segura y la rentabilidad prevista puede ser negativa.</p></section>" + body)
    (folder / "report.html").write_text(page("Monitor de mercado", body), encoding="utf-8")
    (out / "latest.html").write_text(f'<!doctype html><meta charset="utf-8"><a href="{stamp}/report.html">Último informe</a>')
    print(f"Informe {folder / 'report.html'}", flush=True)
    if deep:
        print("Menor riesgo relativo:", ", ".join(safe.ticker.head(5)), flush=True)
        print("Mayor potencial estimado:", ", ".join(potential.ticker.head(5)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--deep", action="store_true", help="Ejecutar modelos cuantitativos profundos por activo")
    parser.add_argument("--capital", type=float, default=10000, help="Capital de referencia de cartera")
    parser.add_argument("--risk", choices=["conservador", "moderado", "agresivo"], default="moderado")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--news-days", type=int, default=3)
    parser.add_argument("--open-minutes", type=int, default=15)
    parser.add_argument("--output", default="results_monitor")
    parser.add_argument("--universe-file", help="JSON verificado con groups.nasdaq y groups.sp500")
    parser.add_argument("--refresh-universe", action="store_true")
    args = parser.parse_args()
    if (not 1 <= args.count <= 100 or args.news_days < 1 or args.open_minutes < 1
            or not np.isfinite(args.capital) or args.capital < .01):
        parser.error("Parámetros fuera de rango")
    try:
        while True:
            try:
                run(args)
            except Exception:
                logging.exception("Falló la actualización")
                if args.once:
                    return 1
            if args.once:
                return 0
            opened = market_open(datetime.now(UTC))
            delay = args.open_minutes * 60 if opened else 3600
            if not opened:
                import exchange_calendars as xcals
                now = pd.Timestamp.now(tz="UTC")
                next_open = xcals.get_calendar("XNYS").next_open(now.floor("min"))
                delay = min(delay, max(1, int((next_open - now).total_seconds())))
            print(f"Mercado {'abierto' if opened else 'cerrado'} · próxima ejecución en {delay//60} min", flush=True)
            time.sleep(delay)
    except KeyboardInterrupt:
        print("Monitor detenido.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
