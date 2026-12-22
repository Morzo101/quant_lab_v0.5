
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

    series.index = index

    return series[~series.index.duplicated(keep="last")].sort_index()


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


def download_single_ticker(ticker, start):
    """Descarga individualmente un ticker para evitar problemas MultiIndex."""

    logging.info("Descargando %s...", ticker)

    try:
        data = yf.download(
            ticker,
            start=start,
            auto_adjust=True,
            progress=False,
            threads=False
        )

        if not data.empty:
            prices = get_close(data, ticker)

            if not prices.empty:
                return prices

    except Exception as exc:
        logging.warning(
            "Primer intento fallido para %s: %s",
            ticker,
            exc
        )

    # Segundo intento usando Ticker.history().
    try:
        logging.info("Segundo intento para %s...", ticker)

        data = yf.Ticker(ticker).history(
            start=start,
            auto_adjust=True
        )

        if not data.empty:
            prices = get_close(data, ticker)

            if not prices.empty:
                return prices

    except Exception as exc:
        logging.error(
            "Segundo intento fallido para %s: %s",
            ticker,
            exc
        )

    raise RuntimeError(
        f"No se pudieron descargar datos de {ticker}."
    )


def download_data(tickers, max_years, manual_fx=None):

    start = (
        pd.Timestamp.today().normalize()
        - pd.DateOffset(years=max_years)
        - pd.Timedelta(days=15)
    )

    downloaded = {}

    # Descargar cada empresa individualmente.
    # Así un error en un ticker no interrumpe los demás.

    for ticker in tickers:

        try:
            downloaded[ticker] = download_single_ticker(
                ticker,
                start
            )

        except Exception as exc:
            logging.error("%s: %s", ticker, exc)

    if not downloaded:
        raise RuntimeError(
            "No se ha podido descargar ningún activo."
        )

    prices = pd.concat(
        downloaded,
        axis=1
    )

    prices.columns = list(downloaded.keys())

    prices = prices.sort_index()

    logging.info(
        "Activos descargados correctamente: %s",
        ", ".join(prices.columns)
    )

    # Descargar EUR/USD.
    if manual_fx is None:

        logging.info("Descargando histórico EUR/USD...")

        try:
            fx_data = yf.download(
                "EURUSD=X",
                start=start,
                auto_adjust=True,
                progress=False
            )

            if fx_data.empty:
                raise RuntimeError("Yahoo Finance no devolvió EUR/USD.")

            fx = get_close(fx_data, "EURUSD=X")

        except Exception as exc:
            raise RuntimeError(
                "No se pudo descargar EUR/USD. "
                "Puedes utilizar --eurusd con un cambio manual. "
                f"Error original: {exc}"
            )

    else:

        fx = pd.Series(
            float(manual_fx),
            index=prices.index,
            dtype=float
        )

    if (fx <= 0).any() or fx.isna().all():
        raise RuntimeError("Los datos EUR/USD no son válidos.")

    fx = fx.reindex(prices.index).ffill().bfill()

    return prices, fx


# ============================================================
# 2. BACKTESTING DE UNA EMPRESA
# ============================================================

def calculate_backtest(
    prices,
    fx,
    ticker,
    years,
    capital,
    fee_eur
):

    prices = prices.dropna()

    if prices.empty:
        raise ValueError(f"No hay precios disponibles para {ticker}.")

    end_date = prices.index[-1]

    # Fecha objetivo hace N años.
    target_date = end_date - pd.DateOffset(years=years)

    available_dates = prices.index[
        prices.index <= target_date
    ]

    if len(available_dates) == 0:
        raise ValueError(
            f"No hay suficientes datos para {ticker}, {years} años."
        )

    entry_date = available_dates[-1]
    exit_date = end_date

    entry_price = float(prices.loc[entry_date])
    exit_price = float(prices.loc[exit_date])

    # Divisas.
    ticker_fx = fx.reindex(prices.index).ffill().bfill()

    entry_fx = float(ticker_fx.loc[entry_date])
    exit_fx = float(ticker_fx.loc[exit_date])

    # Acciones fraccionadas.
    shares = capital / entry_price

    # Comisiones.
    entry_fee = fee_eur * entry_fx
    exit_fee = fee_eur * exit_fx

    # Desembolso inicial.
    initial_outlay = capital + entry_fee

    # Venta.
    gross_sale = shares * exit_price
    net_sale = gross_sale - exit_fee

    # Beneficio neto.
    net_profit = net_sale - initial_outlay

    net_return = (
        net_profit / initial_outlay
    ) * 100

    gross_return = (
        exit_price / entry_price - 1
    ) * 100

    days_held = (exit_date - entry_date).days

    if net_sale > 0 and days_held > 0:

        annualized_return = (
            (net_sale / initial_outlay)
            ** (365.25 / days_held) - 1
        ) * 100

    else:
        annualized_return = np.nan

    # Maximum Drawdown.
    historical_window = prices.loc[entry_date:exit_date]

    drawdown = (
        historical_window
        / historical_window.cummax() - 1
    )

    max_drawdown = drawdown.min() * 100

    # Punto de equilibrio.
    breakeven_price = (
        initial_outlay + exit_fee
    ) / shares

    return {
        "ticker": ticker,
        "horizonte_anios": years,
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
        "precio_equilibrio_usd": breakeven_price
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
        years = result["horizonte_anios"]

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
            label=f"{ticker} · {years} años",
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
        years = result["horizonte_anios"]

        entry_date = pd.Timestamp(result["fecha_compra"])

        ticker_prices = prices[ticker].dropna()

        window = ticker_prices.loc[entry_date:]

        normalized = (
            window / result["precio_compra_usd"]
        ) * 100

        ax.plot(
            normalized.index,
            normalized.values,
            label=f"{ticker} · {years} años"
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
        f"{r['ticker']}\n{r['horizonte_anios']} años"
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
        description="Backtesting histórico multiactivo."
    )

    parser.add_argument(
        "--tickers",
        nargs="+",
        default=["AAPL", "ORCL", "PLTR", "UBS"]
    )

    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=[1, 2, 3, 5]
    )

    parser.add_argument(
        "--capital-usd",
        type=float,
        default=85
    )

    parser.add_argument(
        "--fee-eur",
        type=float,
        default=1
    )

    parser.add_argument(
        "--eurusd",
        type=float,
        default=None,
        help="Cambio manual: USD por EUR."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results_backtest")
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s"
    )

    if args.capital_usd <= 0:
        raise SystemExit("El capital debe ser positivo.")

    if args.fee_eur < 0:
        raise SystemExit("La comisión no puede ser negativa.")

    if not args.years or any(y <= 0 for y in args.years):
        raise SystemExit("Los horizontes deben ser positivos.")

    if args.eurusd is not None and args.eurusd <= 0:
        raise SystemExit("--eurusd debe ser positivo.")

    tickers = list(dict.fromkeys(
        ticker.upper() for ticker in args.tickers
    ))

    # Descargar datos.
    prices, fx = download_data(
        tickers,
        max(args.years),
        args.eurusd
    )

    results = []
    skipped = []

    # Ejecutar el backtesting de cada empresa y horizonte.
    for ticker in prices.columns:

        logging.info("Analizando %s...", ticker)

        ticker_prices = prices[ticker].dropna()

        ticker_fx = (
            fx.reindex(ticker_prices.index)
            .ffill()
            .bfill()
        )

        for years in sorted(set(args.years)):

            try:

                result = calculate_backtest(
                    ticker_prices,
                    ticker_fx,
                    ticker,
                    years,
                    args.capital_usd,
                    args.fee_eur
                )

                results.append(result)

                logging.info(
                    "%s: backtest de %s años completado.",
                    ticker,
                    years
                )

            except ValueError as exc:

                logging.warning(
                    "No se pudo completar %s (%s años): %s",
                    ticker,
                    years,
                    exc
                )

                skipped.append({
                    "ticker": ticker,
                    "horizonte_anios": years,
                    "motivo": str(exc)
                })

    if not results:
        raise RuntimeError(
            "No se pudo completar ningún backtest."
        )

    df = pd.DataFrame(results)

    df = df.sort_values(
        ["ticker", "horizonte_anios"]
    )

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    # Guardar resultados.
    df.to_csv(
        args.output / "backtest_multiactivo.csv",
        index=False
    )

    # Guardar histórico.
    historical_data = prices.copy()

    historical_data["EURUSD_USD_por_EUR"] = (
        fx.reindex(prices.index).ffill().bfill()
    )

    historical_data.to_csv(
        args.output / "historico_multiactivo.csv"
    )

    # Guardar errores de horizontes no disponibles.
    if skipped:

        pd.DataFrame(skipped).to_csv(
            args.output / "horizontes_no_completados.csv",
            index=False
        )

    # Crear gráficos.
    create_graphs(
        prices,
        fx,
        results,
        args.fee_eur,
        args.output
    )

    # Mostrar resultados.
    display_columns = [
        "ticker",
        "horizonte_anios",
        "fecha_compra",
        "precio_compra_usd",
        "precio_venta_usd",
        "acciones",
        "beneficio_neto_usd",
        "rentabilidad_neta_pct",
        "rentabilidad_anualizada_pct",
        "maximum_drawdown_pct"
    ]

    print("\n==============================================")
    print("       QUANT LAB - HISTORICAL BACKTEST")
    print("==============================================\n")

    print(
        df[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print("\nActivos descargados:")
    print(", ".join(prices.columns))

    print("\nResultados guardados en:")
    print(args.output.resolve())

    print("\nAnálisis completado.")


if __name__ == "__main__":
    main()
