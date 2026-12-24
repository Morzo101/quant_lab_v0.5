"""Informes HTML locales por activo, pareja y conjunto de activos."""
from __future__ import annotations

import html
import json
import re
from itertools import combinations
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def link(path: str, label: str) -> str:
    return f'<a href="{esc(quote(path, safe="/"))}">{esc(label)}</a>'


def table_html(frame: pd.DataFrame, limit: int = 40) -> str:
    if frame.empty:
        return "<p>Sin datos disponibles.</p>"
    return frame.head(limit).to_html(escape=True, border=0, na_rep="—",
                                     float_format=lambda x: f"{x:.5g}")


def page(title: str, body: str) -> str:
    return f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title><style>
body{{font:16px system-ui,sans-serif;color:#172335;background:#f5f7fa;margin:0}}
main{{max-width:1150px;margin:auto;padding:2rem}}h1,h2,h3{{color:#163456}}
nav,section{{background:white;border:1px solid #d5dce5;border-radius:8px;padding:1rem;margin:1rem 0}}
a{{color:#0758a8}}table{{border-collapse:collapse;display:block;overflow:auto;max-width:100%;font-size:.9rem}}
td,th{{border:1px solid #d5dce5;padding:.4rem .65rem;text-align:right}}th{{background:#edf2f7}}
img{{max-width:100%;height:auto}}.note{{color:#495b70}}.notice{{background:#fff4d6;padding:.8rem;border-radius:6px}}
</style></head><body><main><h1>{esc(title)}</h1>{body}
<p class="note">Resultados informativos. El rendimiento pasado no garantiza resultados futuros.</p>
</main></body></html>"""


def metrics(prices: pd.Series, days: int) -> dict:
    p = prices.dropna()
    if len(p) < 3:
        return {"sesiones": len(p)}
    r = p.pct_change(fill_method=None).dropna()
    return {"inicio": str(p.index[0].date()), "fin": str(p.index[-1].date()),
            "sesiones": len(p), "retorno_acumulado": p.iloc[-1] / p.iloc[0] - 1,
            "retorno_anualizado": (p.iloc[-1] / p.iloc[0]) ** (days / len(r)) - 1,
            "volatilidad_anual": r.std(ddof=1) * np.sqrt(days),
            "max_drawdown": (p / p.cummax() - 1).min()}


def pair_metrics(prices: pd.DataFrame, a: str, b: str, days: int) -> tuple[pd.DataFrame, dict]:
    common = prices[[a, b]].dropna() if a in prices and b in prices else pd.DataFrame()
    result = {"activo_1": a, "activo_2": b, "sesiones_comunes": len(common)}
    if len(common) < 3:
        return common, result
    r = common.pct_change(fill_method=None).dropna()
    cov = r[a].cov(r[b])
    va, vb = r[a].var(), r[b].var()
    result.update(correlacion=r[a].corr(r[b]) if va > 0 and vb > 0 else np.nan,
                  beta_1_sobre_2=cov / vb if vb > 0 else np.nan,
                  beta_2_sobre_1=cov / va if va > 0 else np.nan,
                  error_seguimiento_anual=(r[a] - r[b]).std() * np.sqrt(days),
                  retorno_relativo_1_sobre_2=(common[a].iloc[-1] / common[a].iloc[0]) /
                                               (common[b].iloc[-1] / common[b].iloc[0]) - 1,
                  inicio=str(common.index[0].date()), fin=str(common.index[-1].date()))
    return common, result


def chart(path: Path, prices: pd.DataFrame, drawdown: bool = False) -> bool:
    if prices.empty or not prices.notna().any().any():
        return False
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2 if drawdown else 1, 1, figsize=(9, 5 if drawdown else 4),
                             squeeze=False)
    ax = axes[0, 0]
    for ticker, series in prices.items():
        p = series.dropna()
        if p.empty:
            continue
        ax.plot(p.index, p / p.iloc[0] * 100, label=ticker)
        if drawdown:
            axes[1, 0].plot(p.index, (p / p.cummax() - 1) * 100, label=ticker)
    ax.set_ylabel("Precio base 100")
    ax.legend(loc="best")
    if drawdown:
        axes[1, 0].set_ylabel("Drawdown (%)")
    for row in axes:
        row[0].grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def ticker_table(name: str, frame: pd.DataFrame, ticker: str, tickers: list[str]):
    """Selecciona filas identificadas por activo o tablas propias de un ticker."""
    for column in ("ticker", "activo"):
        if column in frame.columns:
            selected = frame.loc[frame[column] == ticker]
            return selected if not selected.empty else None
    if name in ("portfolio_pesos", "portfolio_recomendacion", "portfolio_activos") and ticker in frame.index:
        return frame.loc[[ticker]]
    if name in ("historical_rendimientos", "historical_distribucion") and ticker in frame.columns:
        return frame[[ticker]]
    if name == "historical_correlacion" or name == "portfolio_correlacion":
        return frame.loc[[ticker]] if ticker in frame.index else None
    # Los nombres de los módulos incluyen el ticker antes de la estrategia o tabla.
    for module in ("technical", "backtest", "advanced", "factor", "regression", "garch",
                   "machine_learning", "volatility_forecast", "validation"):
        prefix = module + "_"
        if name.startswith(prefix):
            rest = name[len(prefix):]
            matches = [t for t in tickers if rest == t or rest.startswith(t + "_")]
            if matches and max(matches, key=len) == ticker:
                return frame
    return None


def comparison_sections(tickers: list[str], tables: dict) -> str:
    """Compara resultados de módulos que identifican cada activo."""
    sections = []
    for key, title, column in (("backtest_resumen", "Estrategias", "ticker"),
                               ("monte_carlo_resumen", "Monte Carlo", "activo")):
        frame = tables.get(key)
        if frame is not None and column in frame:
            selected = frame.loc[frame[column].isin(tickers)]
            if not selected.empty:
                sections.append(f"<section><h2>{title}</h2>" +
                                table_html(selected, len(selected)) + "</section>")
    technical = []
    for ticker in tickers:
        frame = tables.get("technical_" + ticker)
        if frame is not None and not frame.empty:
            row = frame.iloc[-1].to_dict()
            technical.append({"ticker": ticker, **row})
    if technical:
        sections.append("<section><h2>Última sesión técnica disponible</h2>" +
                        table_html(pd.DataFrame(technical), len(technical)) + "</section>")
    return "".join(sections)


def write_comparison_reports(folder: Path, data: dict, tables: dict, config: dict, images=None) -> None:
    tickers = config["data"]["tickers"]
    days = config["historical"]["trading_days"]
    ticker_dir, pair_dir = folder / "tickers", folder / "pairs"
    ticker_dir.mkdir(exist_ok=True)
    pair_dir.mkdir(exist_ok=True)
    # El índice evita colisiones incluso si dos símbolos producen el mismo nombre de archivo.
    slugs = {t: f"{i:03d}_{re.sub(r'[^A-Za-z0-9._-]', '_', t)}"
             for i, t in enumerate(tickers, 1)}
    paths = {t: f"tickers/{slugs[t]}.html" for t in tickers}
    prices = (pd.concat({t: data[t]["Close"] for t in tickers if t in data}, axis=1).sort_index()
              if data else pd.DataFrame())
    pair_paths = {(a, b): f"pairs/{slugs[a]}__{slugs[b]}.html" for a, b in combinations(tickers, 2)}
    summary = pd.DataFrame([{"ticker": t, **(metrics(prices[t], days) if t in prices else {})}
                            for t in tickers])
    summary.to_csv(folder / "comparison_metrics.csv", index=False)
    pair_rows = []
    for (a, b), path in pair_paths.items():
        common, result = pair_metrics(prices, a, b, days)
        pair_rows.append(result)
        nav = " · ".join([link("../comparison.html", "Comparación general"),
                           link("../report.html", "Informe completo"),
                           link("../" + paths[a], a), link("../" + paths[b], b)])
        body = f"<nav>{nav}</nav><section><h2>Estadísticas en sesiones comunes</h2>"
        if len(common) >= 3:
            frame = pd.DataFrame({t: metrics(common[t], days) for t in (a, b)}).T
            body += table_html(frame)
            image_path = Path(path).with_suffix(".png")
            if chart(folder / image_path, common):
                body += f'<img alt="Precios normalizados" src="{esc(quote(image_path.name))}">'
        else:
            body += "<p>No hay al menos tres precios comunes para comparar.</p>"
        body += "</section><section><h2>Relación entre activos</h2>" + table_html(
            pd.DataFrame([result])) + "</section>"
        fundamentals = tables.get("fundamental_resumen")
        if fundamentals is not None and "ticker" in fundamentals:
            body += "<section><h2>Fundamentales</h2>" + table_html(
                fundamentals.loc[fundamentals["ticker"].isin([a, b])]) + "</section>"
        body += comparison_sections([a, b], tables)
        (folder / path).write_text(page(f"{a} frente a {b}", body), encoding="utf-8")
    pd.DataFrame(pair_rows, columns=None if pair_rows else
                 ["activo_1", "activo_2", "sesiones_comunes"]).to_csv(
                     folder / "pair_metrics.csv", index=False)
    for t in tickers:
        nav = " · ".join([link("../comparison.html", "Comparación general"),
                           link("../report.html", "Informe completo")])
        body = f"<nav>{nav}</nav><section><h2>Resumen histórico</h2>"
        body += table_html(summary.loc[summary["ticker"] == t])
        if t in prices:
            image_path = Path(paths[t]).with_suffix(".png")
            if chart(folder / image_path, prices[[t]], drawdown=True):
                body += f'<img alt="Precio y drawdown" src="{esc(quote(image_path.name))}">'
        body += "</section><section><h2>Comparaciones</h2><ul>"
        for (a, b), path in pair_paths.items():
            if t in (a, b):
                other = b if t == a else a
                body += f"<li>{link('../' + path, 'Comparar con ' + other)}</li>"
        body += "</ul></section>"
        pending = list((images or {}).get(t, []))
        for name, frame in tables.items():
            selected = ticker_table(name, frame, t, tickers)
            if selected is None or selected.empty:
                continue
            for filename, title in pending[:]:
                module = filename.split("_")[0]
                target = ("monte_carlo_resumen" if module == "mc" else
                          "backtest_resumen" if module == "backtest" else "technical_" + t)
                if name == target:
                    body += (f'<section><h2>{esc(title)}</h2><img alt="{esc(title)}" '
                             f'src="../{esc(quote(filename))}"></section>')
                    pending.remove((filename, title))
            preview = selected.tail(40) if len(selected) > 40 and isinstance(selected.index, pd.DatetimeIndex) else selected
            body += (f"<section><h2>{esc(name)}</h2><p>" +
                     link("../" + name + ".csv", "CSV completo del módulo") + "</p>" +
                     table_html(preview) + "</section>")
        for filename, title in pending:
            body += (f'<section><h2>{esc(title)}</h2><img alt="{esc(title)}" '
                     f'src="../{esc(quote(filename))}"></section>')
        body += "<!-- STUDIES_START --><!-- STUDIES_END -->"
        (folder / paths[t]).write_text(page(f"Análisis de {t}", body), encoding="utf-8")
    nav = link("report.html", "Informe completo")
    body = f"<nav>{nav} · {link('comparison_metrics.csv', 'Resumen CSV')} · {link('pair_metrics.csv', 'Parejas CSV')}</nav>"
    if len(tickers) > 5:
        body += '<p class="notice">Se recomienda comparar de 4 a 5 acciones a la vez. Se incluyen todos los activos seleccionados.</p>'
    body += "<section><h2>Informes individuales</h2><ul>" + "".join(
        f"<li>{link(paths[t], t)}</li>" for t in tickers) + "</ul></section>"
    body += "<section><h2>Resumen por activo</h2>" + table_html(summary, len(tickers))
    if not prices.empty:
        common = prices.dropna(how="any")
        if len(common) >= 3:
            if chart(folder / "comparison.png", common):
                body += '<img alt="Precios en sesiones comunes" src="comparison.png">'
        else:
            body += "<p>Sin suficientes sesiones comunes a todos los activos para el gráfico conjunto.</p>"
    body += "</section><section><h2>Correlaciones por pareja</h2><p class='note'>Cada pareja utiliza sus propias sesiones comunes.</p>"
    matrix = pd.DataFrame(np.nan, index=tickers, columns=tickers)
    for t in tickers:
        if t in prices and prices[t].dropna().pct_change(fill_method=None).std() > 0:
            matrix.loc[t, t] = 1.0
    for row in pair_rows:
        a, b = row["activo_1"], row["activo_2"]
        matrix.loc[a, b] = matrix.loc[b, a] = row.get("correlacion", np.nan)
    body += table_html(matrix, len(tickers)) + "</section>"
    if "portfolio_recomendacion" in tables:
        objective = "Máximo Sharpe" if config["portfolio"]["objective"] == "max_sharpe" else "Mínima volatilidad"
        capital = config["portfolio"]["capital"]
        body += (f"<section><h2>Asignación propuesta</h2><p>Capital total {capital:,.2f} · "
                 f"Objetivo {objective}</p>" + table_html(tables["portfolio_recomendacion"],
                                                          len(tables["portfolio_recomendacion"])) +
                 "<p class='note'>Los importes usan la moneda del capital introducido. "
                 "La propuesta depende de retornos y covarianzas históricos. No garantiza ganancias "
                 "ni evita pérdidas. No incluye impuestos, comisiones ni conversión de divisas.</p>")
        for filename, title in (("portfolio.png", "Frontera eficiente"),
                                ("portfolio_allocations.png", "Comparación de asignaciones"),
                                ("portfolio_correlation.png", "Matriz de correlaciones")):
            if (folder / filename).exists():
                body += f'<h3>{title}</h3><img alt="{title}" src="{filename}">'
        body += "</section>"
    for key, title in (("portfolio_activos", "Activos ordenados por Sharpe histórico"),
                       ("fundamental_resumen", "Fundamentales"), ("portfolio_pesos", "Pesos de cartera"),
                       ("portfolio_metricas", "Asignaciones de cartera")):
        if key in tables:
            body += f"<section><h2>{title}</h2>" + table_html(tables[key], len(tables[key])) + "</section>"
    body += comparison_sections(tickers, tables)
    body += "<section><h2>Todas las comparaciones por parejas</h2><ul>" + "".join(
        f"<li>{link(path, a + ' frente a ' + b)}</li>" for (a, b), path in pair_paths.items()) + "</ul></section>"
    (folder / "comparison.html").write_text(page("Comparación general", body), encoding="utf-8")


def add_study_summaries(folder: Path, records: list, tickers: list[str]) -> None:
    """Añade una vista breve de los estudios sin duplicar el historial completo."""
    previews = {t: [] for t in tickers}
    counts = dict.fromkeys(tickers, 0)
    for record in records:
        for name, table in record.get("tables", {}).items():
            matches = [t for t in tickers if name == t or name.startswith(t + "_")]
            named = max(matches, key=len) if matches else None
            for row in table.get("data", []):
                owner = row.get("ticker", row.get("activo", named))
                if owner not in previews:
                    continue
                counts[owner] += 1
                if len(previews[owner]) < 60:
                    previews[owner].append({"estudio": record["index"], "módulo": record["module"],
                                            "tabla": name, "resultado": json.dumps(row, ensure_ascii=False)})
    for path in (folder / "tickers").glob("*.html"):
        # Los nombres se generan en el mismo orden que la configuración.
        index = int(path.name.split("_", 1)[0]) - 1
        if not 0 <= index < len(tickers):
            continue
        ticker = tickers[index]
        section = ("<section><h2>Estudios de profundidad</h2><p>" +
                   link("../studies_report.html", "Resumen de estudios") + " · " +
                   link("../studies_summary.csv", "Todos los resultados CSV") +
                   f"</p><p>{counts[ticker]} filas asociadas al activo. Se muestran hasta 60.</p>" +
                   table_html(pd.DataFrame(previews[ticker]), 60) + "</section>")
        content = path.read_text(encoding="utf-8")
        content = re.sub(r"<!-- STUDIES_START -->.*?<!-- STUDIES_END -->",
                         lambda _: "<!-- STUDIES_START -->" + section + "<!-- STUDIES_END -->",
                         content, flags=re.DOTALL)
        path.write_text(content, encoding="utf-8")
