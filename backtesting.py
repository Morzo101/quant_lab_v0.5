
import argparse
import logging
from pathlib import Path

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def get_close(data, ticker):
    """Extrae Close de Yahoo Finance, incluso con columnas MultiIndex."""

    if isinstance(data.columns, pd.MultiIndex):
        for level in range(data.columns.nlevels):
            if "Close" in data.columns.get_level_values(level):
                close = data.xs(
                    "Close",
                    axis=1,
                    level=level
                )

                if isinstance(close, pd.DataFrame):
                    if ticker in close.columns:
                        close = close[ticker]
                    else:
                        close = close.iloc[:, 0]

                return close

        raise ValueError("No se encontró la columna Close.")

    if "Close" in data.columns:
        return data["Close"]

    raise ValueError("No se encontraron precios de cierre.")


def clean_series(series):
    """Limpia una serie temporal descargada."""

    series = series.dropna().copy()

    index = pd.DatetimeIndex(pd.to_datetime(series.index))

    if index.tz is not None:
        index = index.tz_convert(None)

    series.index = index

    return series.sort_index()


def download_data(max_years, manual_fx=None):

    start = (
        pd.Timestamp.today().normalize()
        - pd.DateOffset(years=max_years)
        - pd.Timedelta(days=15)
    )

    logging.info("Descargando precios históricos de AAPL...")

    stock_data = yf.download(
        "AAPL",
        start=start,
        auto_adjust=True,
        progress=False
    )

    if stock_data.empty:
        raise RuntimeError("No se pudieron descargar datos de AAPL.")

    prices = clean_series(
        get_close(stock_data, "AAPL")
    )

    if manual_fx is not None:
        fx = pd.Series(
            manual_fx,
            index=prices.index,
            dtype=float
        )

    else:
        logging.info("Descargando histórico EUR/USD...")

        fx_data = yf.download(
            "EURUSD=X",
            start=start,
            auto_adjust=True,
            progress=False
        )

        if fx_data.empty:
            raise RuntimeError(
                "No se pudo descargar EUR/USD. "
                "Utiliza --eurusd para introducir un cambio manual."
            )

        fx = clean_series(
            get_close(fx_data, "EURUSD=X")
        )

        fx = fx.reindex(prices.index).ffill().bfill()

    if fx.isna().any() or (fx <= 0).any():
        raise RuntimeError("Hay valores de EUR/USD inválidos.")

    return prices, fx


def calculate_backtest(
    prices,
    fx,
    years,
    capital,
    fee_eur
):

    end_date = prices.index[-1]

    # Fecha objetivo: misma fecha del calendario hace N años.
    target_date = end_date - pd.DateOffset(years=years)

    # Última sesión bursátil disponible en o antes de la fecha objetivo.
    available_dates = prices.index[prices.index <= target_date]

    if len(available_dates) == 0:
        raise ValueError(
            f"No hay datos suficientes para el horizonte de {years} años."
        )

    entry_date = available_dates[-1]
    exit_date = end_date

    entry_price = float(prices.loc[entry_date])
    exit_price = float(prices.loc[exit_date])

    # Número de acciones fraccionadas adquiridas.
    shares = capital / entry_price

    # Conversión de las comisiones EUR a USD.
    entry_fx = float(fx.loc[entry_date])
    exit_fx = float(fx.loc[exit_date])

    entry_fee = fee_eur * entry_fx
    exit_fee = fee_eur * exit_fx

    # Desembolso inicial incluyendo comisión de compra.
    initial_outlay = capital + entry_fee

    # Valor de las acciones en la venta.
    gross_sale = shares * exit_price

    # Ingreso neto después de la comisión de venta.
    net_sale = gross_sale - exit_fee

    # Resultado final.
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

    # Maximum Drawdown durante el periodo.
    historical_window = prices.loc[entry_date:exit_date]

    drawdown = (
        historical_window
        / historical_window.cummax() - 1
    )

    max_drawdown = drawdown.min() * 100

    # Precio que necesitaríamos para recuperar todo el desembolso.
    breakeven_price = (
        initial_outlay + exit_fee
    ) / shares

    return {
        "horizonte_anios": years,
        "fecha_objetivo": target_date.date(),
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


def create_graphs(prices, fx, results, capital, fee_eur, output):

    output.mkdir(parents=True, exist_ok=True)

    # Gráfico 1: evolución de cada inversión en porcentaje neto.
    fig, ax = plt.subplots(figsize=(13, 7))

    for result in results:

        years = result["horizonte_anios"]
        entry_date = pd.Timestamp(result["fecha_compra"])

        entry_price = result["precio_compra_usd"]
        entry_fx = result["comision_compra_usd"] / fee_eur if fee_eur else 1

        shares = result["acciones"]
        initial_outlay = result["desembolso_total_usd"]

        window = prices.loc[entry_date:]

        # Valor liquidable: descuentamos la posible comisión de venta
        # en cada fecha, usando el cambio EUR/USD histórico.
        fx_window = fx.loc[window.index]

        net_liquidation = (
            shares * window - fee_eur * fx_window
        )

        roi_path = (
            net_liquidation / initial_outlay - 1
        ) * 100

        ax.plot(
            roi_path.index,
            roi_path.values,
            label=f"Compra hace {years} años",
            linewidth=1.8
        )

    ax.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
        label="Punto de equilibrio"
    )

    ax.set_title("AAPL: evolución de inversiones históricas")
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Rentabilidad neta hipotética (%)")
    ax.grid(alpha=0.25)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output / "backtest_evolucion.png", dpi=160)
    plt.close()

    # Gráfico 2: precio normalizado desde cada compra.
    fig, ax = plt.subplots(figsize=(13, 7))

    for result in results:

        entry_date = pd.Timestamp(result["fecha_compra"])
        years = result["horizonte_anios"]

        window = prices.loc[entry_date:]

        normalized = (
            window / float(result["precio_compra_usd"])
        ) * 100

        ax.plot(
            normalized.index,
            normalized.values,
            label=f"{years} años",
            linewidth=1.8
        )

    ax.axhline(
        100,
        color="black",
        linestyle="--",
        label="Precio de compra"
    )

    ax.set_title("AAPL: evolución normalizada del precio")
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Índice de precio (100 = compra)")
    ax.legend()
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(output / "backtest_precio_normalizado.png", dpi=160)
    plt.close()

    # Gráfico 3: rentabilidad final neta.
    horizons = [
        str(r["horizonte_anios"]) + " años"
        for r in results
    ]

    returns = [
        r["rentabilidad_neta_pct"]
        for r in results
    ]

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(horizons, returns)

    ax.axhline(
        0,
        color="black",
        linestyle="--"
    )

    ax.set_title("AAPL: rentabilidad neta por horizonte")
    ax.set_ylabel("Rentabilidad neta (%)")

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.savefig(output / "backtest_comparacion.png", dpi=160)
    plt.close()


def main():

    parser = argparse.ArgumentParser(
        description="Backtesting histórico de Apple."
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

    prices, fx = download_data(
        max(args.years),
        args.eurusd
    )

    results = []

    for years in sorted(set(args.years)):

        result = calculate_backtest(
            prices,
            fx,
            years,
            args.capital_usd,
            args.fee_eur
        )

        results.append(result)

    df = pd.DataFrame(results)

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        args.output / "backtest_AAPL.csv",
        index=False
    )

    create_graphs(
        prices,
        fx,
        results,
        args.capital_usd,
        args.fee_eur,
        args.output
    )

    pd.DataFrame({
        "fecha": prices.index,
        "precio_ajustado_usd": prices.values,
        "EURUSD_USD_por_EUR": fx.values
    }).to_csv(
        args.output / "historico_AAPL.csv",
        index=False
    )

    print("\n========== AAPL HISTORICAL BACKTEST ==========\n")

    display_columns = [
        "horizonte_anios",
        "fecha_compra",
        "fecha_venta",
        "precio_compra_usd",
        "precio_venta_usd",
        "acciones",
        "beneficio_neto_usd",
        "rentabilidad_neta_pct",
        "rentabilidad_anualizada_pct",
        "maximum_drawdown_pct"
    ]

    print(
        df[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print(f"\nResultados guardados en: {args.output.resolve()}")


if __name__ == "__main__":
    main()
