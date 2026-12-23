
import argparse
import logging
from pathlib import Path

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 1. DESCARGA Y LIMPIEZA DE DATOS
# ============================================================

def clean_series(series):
    """Limpia una serie temporal descargada."""

    series = pd.to_numeric(series, errors="coerce").dropna().copy()

    index = pd.DatetimeIndex(pd.to_datetime(series.index))

    if index.tz is not None:
        index = index.tz_localize(None)

    series.index = index.normalize()
    series = series[~series.index.duplicated(keep="last")].sort_index()
    return series[series > 0]


def get_close(data, ticker):
    """Extrae Close de Yahoo Finance con o sin columnas MultiIndex."""

    if isinstance(data.columns, pd.MultiIndex):

        for level in range(data.columns.nlevels):

            if "Close" in data.columns.get_level_values(level):

                close = data.xs(
                    "Close",
                    axis=1,
                    level=level,
                    drop_level=True
                )

                if isinstance(close, pd.Series):
                    return clean_series(close)

                close.columns = [str(c) for c in close.columns]

                if ticker in close.columns:
                    return clean_series(close[ticker])

                if len(close.columns) == 1:
                    return clean_series(close.iloc[:, 0])

                raise ValueError(
                    f"No se encontró la columna de {ticker}."
                )

        raise ValueError("No se encontró la columna Close.")

    if "Close" in data.columns:
        return clean_series(data["Close"])

    raise ValueError("No se encontraron precios de cierre.")


PERIOD_CHOICES = ["1mo", "3mo", "6mo", "1y", "2y", "3y", "5y", "10y", "max"]


def download_single_ticker(ticker, period=None, start=None, end=None):
    """Descarga un ticker individualmente, admitiendo periodo o fechas."""
    logging.info("Descargando %s...", ticker)
    kwargs = {"auto_adjust": True, "interval": "1d"}
    if start is not None:
        kwargs["start"] = pd.Timestamp(start).strftime("%Y-%m-%d")
    else:
        kwargs["period"] = period or "5y"
    if end is not None:
        # Yahoo trata end como exclusivo; el argumento del usuario es inclusivo.
        kwargs["end"] = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    errors = []
    try:
        data = yf.Ticker(ticker).history(**kwargs)
        if not data.empty:
            prices = get_close(data, ticker)
            if not prices.empty:
                return prices
    except Exception as exc:
        errors.append(str(exc))

    try:
        data = yf.download(ticker, **dict(kwargs, progress=False, threads=False))
        if not data.empty:
            prices = get_close(data, ticker)
            if not prices.empty:
                return prices
    except Exception as exc:
        errors.append(str(exc))

    detail = " | ".join(errors) if errors else "Yahoo Finance devolvió datos vacíos."
    raise RuntimeError(f"No se pudieron descargar datos de {ticker}: {detail}")


def download_data(tickers, max_years=None, manual_fx=None,
                  period=None, start=None, end=None):
    """Descarga precios de cada activo y EUR/USD para el intervalo solicitado."""
    download_period = period
    download_start = start
    if start is None and period is None:
        years = max_years or 5
        download_start = (pd.Timestamp.today().normalize()
                          - pd.DateOffset(years=years) - pd.Timedelta(days=15))
        download_start = download_start.strftime("%Y-%m-%d")
    elif start is None and period not in (None, "max"):
        # Descargamos unos días extra para que la primera sesión de entrada
        # no quede fuera por fines de semana o festivos al calcular, por ejemplo, 3mo.
        download_start = (pd.Timestamp.today().normalize()
                          - period_offset(period) - pd.Timedelta(days=15))
        download_start = download_start.strftime("%Y-%m-%d")
        download_period = None

    downloaded = {}
    failed = []
    for ticker in tickers:
        try:
            downloaded[ticker] = download_single_ticker(
                ticker, period=download_period, start=download_start, end=end
            )
        except Exception as exc:
            failed.append(f"{ticker}: {exc}")
            logging.error("%s", failed[-1])

    if not downloaded:
        raise RuntimeError("No se ha podido descargar ningún activo. " + " | ".join(failed))

    # En backtesting cada activo conserva sus propias sesiones bursátiles.
    # No se exige intersección de fechas entre bolsas diferentes.
    prices = pd.concat(downloaded, axis=1).sort_index()
    prices.columns = list(downloaded.keys())
    prices = prices.dropna(how="all")

    logging.info("Activos descargados: %s", ", ".join(prices.columns))
    if failed:
        logging.warning("Se continuará sin los activos no descargados: %s", "; ".join(failed))

    if manual_fx is None:
        logging.info("Descargando histórico EUR/USD...")
        try:
            fx = download_single_ticker(
                "EURUSD=X", period=download_period, start=download_start, end=end
            ).rename("EURUSD")
        except Exception as exc:
            raise RuntimeError(
                "No se pudo descargar EUR/USD. Puedes utilizar --eurusd con un "
                f"cambio manual (USD por EUR). Error original: {exc}"
            ) from exc
    else:
        if manual_fx <= 0:
            raise ValueError("--eurusd debe ser mayor que cero.")
        fx = pd.Series(float(manual_fx), index=prices.index, name="EURUSD", dtype=float)

    if fx.empty or (fx.dropna() <= 0).any():
        raise RuntimeError("Los datos EUR/USD no son válidos.")
    fx = fx.reindex(prices.index).ffill().bfill()
    if fx.isna().any():
        raise RuntimeError("No se pudo alinear EUR/USD con las fechas de los activos.")

    return prices, fx


def validate_dates(start, end):
    """Valida fechas ISO; end se interpreta como día incluido."""
    if end and not start:
        raise SystemExit("--end requiere también --start.")
    if not start:
        return None, None
    try:
        start_ts = pd.Timestamp(start).normalize()
        end_ts = pd.Timestamp(end).normalize() if end else pd.Timestamp.today().normalize()
    except Exception as exc:
        raise SystemExit("Las fechas deben tener formato YYYY-MM-DD.") from exc
    if end_ts < start_ts:
        raise SystemExit("--end no puede ser anterior a --start.")
    if end_ts > pd.Timestamp.today().normalize():
        raise SystemExit("--end no puede ser una fecha futura.")
    return start_ts.strftime("%Y-%m-%d"), end_ts.strftime("%Y-%m-%d")


def period_offset(period):
    """Convierte un periodo Yahoo admitido en un desplazamiento de calendario."""
    if period == "max":
        return None
    if period.endswith("mo"):
        return pd.DateOffset(months=int(period[:-2]))
    if period.endswith("y"):
        return pd.DateOffset(years=int(period[:-1]))
    raise ValueError(f"Periodo no admitido: {period}")


# ============================================================
# 2. BACKTESTING DE UNA EMPRESA
# ============================================================

def calculate_backtest(
    prices,
    fx,
    ticker,
    years,
    capital,
    fee_eur,
    period=None,
    start_date=None,
    end_date=None,
):
    """Simula una compra inicial y venta final en fechas históricas."""
    prices = prices.dropna().sort_index()
    if len(prices) < 2:
        raise ValueError(f"No hay suficientes precios disponibles para {ticker}.")

    available_exit_dates = prices.index
    if end_date is not None:
        available_exit_dates = available_exit_dates[
            available_exit_dates <= pd.Timestamp(end_date)
        ]
    if len(available_exit_dates) == 0:
        raise ValueError(f"No hay sesiones de {ticker} hasta la fecha final solicitada.")
    exit_date = available_exit_dates[-1]

    if start_date is not None:
        candidates = prices.index[
            (prices.index >= pd.Timestamp(start_date)) & (prices.index <= exit_date)
        ]
        if len(candidates) == 0:
            raise ValueError(f"No hay sesiones de {ticker} dentro de las fechas solicitadas.")
        entry_date = candidates[0]
        horizon_label = f"{start_date} a {exit_date.date()}"
        period_label = "fechas_personalizadas"
        horizon_years = np.nan
    elif period is not None:
        offset = period_offset(period)
        if offset is None:
            entry_date = prices.index[0]
        else:
            target_date = exit_date - offset
            candidates = prices.index[prices.index <= target_date]
            if len(candidates) == 0:
                raise ValueError(f"No hay suficientes datos de {ticker} para {period}.")
            entry_date = candidates[-1]
        horizon_label = period
        period_label = period
        horizon_years = np.nan
    else:
        if years is None or years <= 0:
            raise ValueError("El horizonte en años debe ser positivo.")
        target_date = exit_date - pd.DateOffset(years=years)
        candidates = prices.index[prices.index <= target_date]
        if len(candidates) == 0:
            raise ValueError(f"No hay suficientes datos de {ticker} para {years} años.")
        entry_date = candidates[-1]
        horizon_label = f"{years} año(s)"
        period_label = f"{years}y"
        horizon_years = years

    if entry_date >= exit_date:
        raise ValueError(f"El intervalo de {ticker} debe incluir al menos dos sesiones.")

    entry_price = float(prices.loc[entry_date])
    exit_price = float(prices.loc[exit_date])
    ticker_fx = fx.reindex(prices.index).ffill().bfill()
    entry_fx = float(ticker_fx.loc[entry_date])
    exit_fx = float(ticker_fx.loc[exit_date])

    # Se conserva el supuesto del proyecto: el capital se invierte íntegramente
    # en acciones fraccionadas y las comisiones se pagan aparte.
    shares = capital / entry_price
    entry_fee = fee_eur * entry_fx
    exit_fee = fee_eur * exit_fx
    initial_outlay = capital + entry_fee
    gross_sale = shares * exit_price
    net_sale = gross_sale - exit_fee
    net_profit = net_sale - initial_outlay
    net_return = (net_profit / initial_outlay) * 100.0
    gross_return = (exit_price / entry_price - 1.0) * 100.0

    days_held = max((exit_date - entry_date).days, 1)
    if net_sale > 0:
        annualized_return = ((net_sale / initial_outlay) ** (365.25 / days_held) - 1) * 100
    else:
        annualized_return = np.nan

    historical_window = prices.loc[entry_date:exit_date]
    drawdown = historical_window / historical_window.cummax() - 1
    max_drawdown = float(drawdown.min() * 100)
    breakeven_price = (initial_outlay + exit_fee) / shares

    return {
        "ticker": ticker,
        "periodo": period_label,
        "horizonte_label": horizon_label,
        "horizonte_anios": horizon_years,
        "fecha_compra": entry_date.date(),
        "fecha_venta": exit_date.date(),
        "dias_invertidos": days_held,
        "precio_compra_usd": entry_price,
        "precio_venta_usd": exit_price,
        "acciones": shares,
        "capital_usd": capital,
        "comision_compra_usd": entry_fee,
        "comision_venta_usd": exit_fee,
        "desembolso_total_usd": initial_outlay,
        "venta_bruta_usd": gross_sale,
        "venta_neta_usd": net_sale,
        "beneficio_neto_usd": net_profit,
        "rentabilidad_bruta_pct": gross_return,
        "rentabilidad_neta_pct": net_return,
        "rentabilidad_anualizada_pct": annualized_return,
        "maximum_drawdown_pct": max_drawdown,
        "precio_equilibrio_usd": breakeven_price,
    }


# ============================================================
# 3. GENERACIÓN DE GRÁFICOS MULTIACTIVO
# ============================================================

def create_graphs(prices, fx, results, fee_eur, output):

    output.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # GRÁFICO 1: EVOLUCIÓN DE LA RENTABILIDAD NETA
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(14, 7))

    for result in results:

        ticker = result["ticker"]
        horizon_label = result["horizonte_label"]

        entry_date = pd.Timestamp(result["fecha_compra"])

        ticker_prices = prices[ticker].dropna()

        window = ticker_prices.loc[entry_date:]

        ticker_fx = fx.reindex(window.index).ffill().bfill()

        shares = result["acciones"]
        initial_outlay = result["desembolso_total_usd"]

        net_liquidation = (
            shares * window - fee_eur * ticker_fx
        )

        roi_path = (
            net_liquidation / initial_outlay - 1
        ) * 100

        ax.plot(
            roi_path.index,
            roi_path.values,
            label=f"{ticker} · {horizon_label}",
            linewidth=1.5
        )

    ax.axhline(
        0,
        color="black",
        linestyle="--",
        label="Punto de equilibrio"
    )

    ax.set_title("Backtesting: evolución de rentabilidad neta")
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Rentabilidad neta (%)")

    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(output / "01_evolucion_rentabilidad.png", dpi=160)
    plt.close()

    # --------------------------------------------------------
    # GRÁFICO 2: PRECIO NORMALIZADO
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(14, 7))

    for result in results:

        ticker = result["ticker"]
        horizon_label = result["horizonte_label"]

        entry_date = pd.Timestamp(result["fecha_compra"])

        ticker_prices = prices[ticker].dropna()

        window = ticker_prices.loc[entry_date:]

        normalized = (
            window / result["precio_compra_usd"]
        ) * 100

        ax.plot(
            normalized.index,
            normalized.values,
            label=f"{ticker} · {horizon_label}"
        )

    ax.axhline(
        100,
        color="black",
        linestyle="--",
        label="Precio de compra"
    )

    ax.set_title("Evolución normalizada de los precios")
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Índice (100 = compra)")

    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(output / "02_precios_normalizados.png", dpi=160)
    plt.close()

    # --------------------------------------------------------
    # GRÁFICO 3: COMPARACIÓN DE RENTABILIDADES
    # --------------------------------------------------------

    labels = [
        f"{r['ticker']}\n{r['horizonte_label']}"
        for r in results
    ]

    returns = [
        r["rentabilidad_neta_pct"]
        for r in results
    ]

    fig, ax = plt.subplots(figsize=(14, 7))

    bars = ax.bar(
        labels,
        returns
    )

    ax.axhline(
        0,
        color="black",
        linestyle="--"
    )

    ax.set_title("Rentabilidad neta por activo y horizonte")
    ax.set_ylabel("Rentabilidad neta (%)")

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=3,
        fontsize=8
    )

    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.savefig(output / "03_comparacion_rentabilidad.png", dpi=160)
    plt.close()

    # --------------------------------------------------------
    # GRÁFICO 4: MAXIMUM DRAWDOWN
    # --------------------------------------------------------

    drawdowns = [
        r["maximum_drawdown_pct"]
        for r in results
    ]

    fig, ax = plt.subplots(figsize=(14, 7))

    ax.bar(
        labels,
        drawdowns
    )

    ax.set_title("Maximum Drawdown por activo y horizonte")
    ax.set_ylabel("Caída máxima (%)")

    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.savefig(output / "04_maximum_drawdown.png", dpi=160)
    plt.close()


# ============================================================
# 4. PROGRAMA PRINCIPAL
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Backtesting histórico multiactivo con periodos y fechas configurables."
    )
    parser.add_argument("--tickers", nargs="+", default=["AAPL", "ORCL", "PLTR", "UBS"],
                        help="Tickers de Yahoo Finance, por ejemplo IONQ TSM NVDA.")
    parser.add_argument("--years", nargs="+", type=int, default=None,
                        help="Horizontes históricos en años (por defecto: 1 2 3 5).")
    parser.add_argument("--period", choices=PERIOD_CHOICES, default=None,
                        help="Un único periodo de inversión: 1mo, 3mo, 6mo, 1y, 2y, 3y, 5y, 10y o max.")
    parser.add_argument("--start", default=None, help="Fecha de compra YYYY-MM-DD (incluida).")
    parser.add_argument("--end", default=None, help="Fecha de venta YYYY-MM-DD (incluida). Por defecto, hoy.")
    parser.add_argument("--capital-usd", type=float, default=85.0,
                        help="Capital invertido en cada activo, en USD; comisión aparte.")
    parser.add_argument("--fee-eur", type=float, default=1.0,
                        help="Comisión por compra y por venta, en EUR.")
    parser.add_argument("--eurusd", type=float, default=None,
                        help="Cambio manual constante: USD por EUR.")
    parser.add_argument("--output", type=Path, default=Path("results_backtest"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.capital_usd <= 0:
        raise SystemExit("El capital debe ser positivo.")
    if args.fee_eur < 0:
        raise SystemExit("La comisión no puede ser negativa.")
    if args.eurusd is not None and args.eurusd <= 0:
        raise SystemExit("--eurusd debe ser positivo.")

    start, end = validate_dates(args.start, args.end)
    selected_modes = sum(bool(x) for x in [args.period, start, args.years])
    if selected_modes > 1:
        raise SystemExit("Utiliza solo uno: --period, --start/--end o --years.")
    years_list = sorted(set(args.years or [1, 2, 3, 5])) if not args.period and not start else []
    if years_list and any(y <= 0 for y in years_list):
        raise SystemExit("Todos los horizontes en años deben ser positivos.")

    tickers = list(dict.fromkeys(t.upper().strip() for t in args.tickers if t.strip()))
    if not tickers:
        raise SystemExit("Debes indicar al menos un ticker.")

    max_years = max(years_list) if years_list else None
    prices, fx = download_data(
        tickers=tickers,
        max_years=max_years,
        manual_fx=args.eurusd,
        period=args.period,
        start=start,
        end=end,
    )

    results = []
    skipped = []
    for ticker in prices.columns:
        logging.info("Analizando %s...", ticker)
        ticker_prices = prices[ticker].dropna()
        ticker_fx = fx.reindex(ticker_prices.index).ffill().bfill()
        specifications = []
        if args.period:
            specifications.append({"years": None, "period": args.period,
                                   "start_date": None, "end_date": None,
                                   "label": args.period})
        elif start:
            specifications.append({"years": None, "period": None,
                                   "start_date": start, "end_date": end,
                                   "label": f"{start}_{end}"})
        else:
            specifications.extend({"years": years, "period": None,
                                    "start_date": None, "end_date": None,
                                    "label": f"{years}y"} for years in years_list)

        for spec in specifications:
            try:
                result = calculate_backtest(
                    ticker_prices, ticker_fx, ticker,
                    spec["years"], args.capital_usd, args.fee_eur,
                    period=spec["period"],
                    start_date=spec["start_date"],
                    end_date=spec["end_date"],
                )
                results.append(result)
                logging.info("%s: backtest %s completado.", ticker, result["horizonte_label"])
            except ValueError as exc:
                logging.warning("No se pudo completar %s (%s): %s", ticker, spec["label"], exc)
                skipped.append({"ticker": ticker, "periodo": spec["label"], "motivo": str(exc)})

    if not results:
        raise RuntimeError("No se pudo completar ningún backtest.")

    df = pd.DataFrame(results).sort_values(["ticker", "fecha_compra"])
    args.output.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output / "backtest_multiactivo.csv", index=False)
    prices.to_csv(args.output / "historico_multiactivo.csv", index_label="fecha")
    fx.rename("EURUSD_USD_por_EUR").to_csv(args.output / "eurusd_historico.csv", index_label="fecha")
    if skipped:
        pd.DataFrame(skipped).to_csv(args.output / "horizontes_no_completados.csv", index=False)

    create_graphs(prices, fx, results, args.fee_eur, args.output)

    display_columns = [
        "ticker", "periodo", "fecha_compra", "fecha_venta",
        "precio_compra_usd", "precio_venta_usd", "acciones",
        "beneficio_neto_usd", "rentabilidad_neta_pct",
        "rentabilidad_anualizada_pct", "maximum_drawdown_pct",
    ]
    print("\n==============================================")
    print("       QUANT LAB - HISTORICAL BACKTEST")
    print("==============================================\n")
    print(df[display_columns].round(3).to_string(index=False))
    if skipped:
        print("\nHorizontes no completados:")
        for item in skipped:
            print(f"- {item['ticker']} ({item['periodo']}): {item['motivo']}")
    print("\nActivos descargados:")
    print(", ".join(prices.columns))
    print("\nResultados guardados en:")
    print(args.output.resolve())
    print("\nNota: capital invertido en acciones y comisiones pagadas aparte.")
    print("El backtest no incluye impuestos, spread, slippage ni costes adicionales del bróker.")


if __name__ == "__main__":
    main()
