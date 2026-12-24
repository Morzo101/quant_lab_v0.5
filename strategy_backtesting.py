#!/usr/bin/env python3
"""Backtesting de una estrategia SMA long/cash frente a buy-and-hold.

La señal se calcula con el cierre del día anterior y se aplica al siguiente
rendimiento diario. No se utilizan posiciones cortas ni apalancamiento.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from indicators import TRADING_DAYS

PERIOD_CHOICES = ("1mo", "3mo", "6mo", "1y", "2y", "3y", "5y", "10y", "max")


def build_sma_positions(
    close: pd.Series,
    fast_window: int = 50,
    slow_window: int = 200,
) -> pd.Series:
    """Genera una posición long/cash con cruce de medias y un día de retraso.

    La posición vale 1 cuando la SMA rápida supera a la lenta, y 0 en caso
    contrario. La señal del cierre de t se ejecuta en el cierre de t+1. Como
    solo utilizamos cierres diarios, la rentabilidad empieza después de esa
    ejecución; así evitamos operar retrospectivamente al precio que generó la señal.
    Los primeros valores quedan como NaN hasta disponer de señal válida.
    """
    if fast_window <= 0 or slow_window <= 0:
        raise ValueError("Las ventanas deben ser enteros positivos.")
    if fast_window >= slow_window:
        raise ValueError("La ventana rápida debe ser menor que la lenta.")

    prices = pd.to_numeric(close, errors="coerce").dropna().astype(float).sort_index()
    if prices.empty:
        raise ValueError("No hay precios válidos.")
    if (prices <= 0).any():
        raise ValueError("Todos los precios deben ser positivos.")

    fast_sma = prices.rolling(fast_window, min_periods=fast_window).mean()
    slow_sma = prices.rolling(slow_window, min_periods=slow_window).mean()
    valid = fast_sma.notna() & slow_sma.notna()
    signal = (fast_sma > slow_sma).astype(float).where(valid)
    return signal.shift(1).rename("position")


def simulate_equity_curve(
    close: pd.Series,
    positions: pd.Series,
    capital_usd: float,
    fee_usd_one_way: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Simula la curva de capital con comisiones por cada cambio de posición.

    El capital empieza en efectivo. Cada cambio 0->1 o 1->0 se ejecuta al
    cierre de la fecha y cuesta una comisión. El rendimiento entre dos cierres
    se aplica a la posición que ya estaba abierta antes de ese intervalo. En
    la última fecha se liquida cualquier posición abierta. Las comisiones se
    descuentan del propio capital de la cartera.
    """
    if capital_usd <= 0:
        raise ValueError("El capital debe ser positivo.")
    if fee_usd_one_way < 0:
        raise ValueError("La comisión no puede ser negativa.")

    frame = pd.concat(
        [pd.to_numeric(close, errors="coerce").rename("close"),
         pd.to_numeric(positions, errors="coerce").rename("position")],
        axis=1,
    ).dropna().sort_index()
    if len(frame) < 2:
        raise ValueError("Se necesitan al menos dos sesiones con posición válida.")
    if (frame["close"] <= 0).any():
        raise ValueError("Los precios deben ser positivos.")
    if not frame["position"].isin([0.0, 1.0]).all():
        raise ValueError("Las posiciones solo pueden ser 0 (efectivo) o 1 (largo).")

    equity = float(capital_usd)
    previous_position = 0.0
    transaction_count = 0
    entry_count = 0
    exit_count = 0
    paid_fees = 0.0
    equity_values: list[float] = []
    transaction_flags: list[int] = []
    prices = frame["close"].to_numpy(dtype=float)
    target_positions = frame["position"].to_numpy(dtype=float)

    actual_positions: list[float] = []
    for i, requested_target in enumerate(target_positions):
        # Primero se reconoce el rendimiento hasta el cierre de hoy con la
        # posición que ya estaba abierta desde el cierre anterior.
        if i > 0:
            market_return = prices[i] / prices[i - 1] - 1.0
            equity *= 1.0 + previous_position * market_return

        # Las señales se ejecutan al cierre. En la última fecha no abrimos una
        # posición nueva: no existiría una sesión posterior en la que invertir.
        final_date = i == len(target_positions) - 1
        target = 0.0 if final_date else requested_target
        changed = target != previous_position
        if changed:
            equity -= fee_usd_one_way
            paid_fees += fee_usd_one_way
            transaction_count += 1
            if target == 1.0:
                entry_count += 1
            else:
                exit_count += 1

        if equity <= 0 or not np.isfinite(equity):
            raise ValueError(
                "El capital se ha agotado. Reduce las comisiones o aumenta el capital."
            )

        equity_values.append(equity)
        actual_positions.append(target)
        transaction_flags.append(int(changed))
        previous_position = target

    curve = pd.DataFrame(
        {
            "close": frame["close"],
            "position": actual_positions,
            "transaction": transaction_flags,
            "equity_usd": equity_values,
        },
        index=frame.index,
    )
    curve.index.name = "date"

    net_returns = curve["equity_usd"].pct_change()
    net_returns.iloc[0] = curve["equity_usd"].iloc[0] / capital_usd - 1.0
    daily_vol = float(net_returns.std(ddof=1)) if len(net_returns) > 1 else np.nan
    annualized_vol = daily_vol * np.sqrt(TRADING_DAYS) * 100 if np.isfinite(daily_vol) else np.nan
    sharpe = (
        float(net_returns.mean() / daily_vol * np.sqrt(TRADING_DAYS))
        if np.isfinite(daily_vol) and daily_vol > 0 else np.nan
    )

    elapsed_days = max((curve.index[-1] - curve.index[0]).days, 1)
    total_return = (equity_values[-1] / capital_usd - 1.0) * 100.0
    annualized_return = (
        ((equity_values[-1] / capital_usd) ** (365.25 / elapsed_days) - 1.0) * 100.0
        if equity_values[-1] > 0 else np.nan
    )
    running_peak = np.maximum.accumulate(
        np.concatenate(([capital_usd], np.asarray(equity_values, dtype=float)))
    )[1:]
    max_drawdown = float(np.min(np.asarray(equity_values) / running_peak - 1.0) * 100.0)

    metrics = {
        "capital_inicial_usd": float(capital_usd),
        "capital_final_usd": float(equity_values[-1]),
        "rentabilidad_neta_pct": float(total_return),
        "rentabilidad_anualizada_pct": float(annualized_return),
        "volatilidad_anualizada_pct": float(annualized_vol),
        "sharpe_sin_rf": float(sharpe),
        "max_drawdown_pct": float(max_drawdown),
        "tiempo_en_mercado_pct": float(np.mean(target_positions[:-1]) * 100.0),
        "operaciones_completas": int(entry_count),
        "transacciones": int(transaction_count),
        "comisiones_totales_usd": float(paid_fees),
    }
    curve["daily_return_pct"] = net_returns * 100.0
    return curve, metrics


def _save_comparison_plot(
    ticker: str,
    strategy_curve: pd.DataFrame,
    benchmark_curve: pd.DataFrame,
    fast_window: int,
    slow_window: int,
    output: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(13, 6.5))
    strategy_index = strategy_curve["equity_usd"] / strategy_curve["equity_usd"].iloc[0] * 100
    benchmark_index = benchmark_curve["equity_usd"] / benchmark_curve["equity_usd"].iloc[0] * 100
    ax.plot(strategy_index.index, strategy_index, label=f"SMA {fast_window}/{slow_window}")
    ax.plot(benchmark_index.index, benchmark_index, label="Buy & Hold")
    ax.axhline(100, linestyle="--", linewidth=0.9, label="Capital inicial normalizado")
    ax.set_title(f"{ticker} · Estrategia SMA frente a Buy & Hold")
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Evolución del capital (base 100)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    safe_ticker = ticker.replace("/", "_").replace("\\", "_").replace(".", "_")
    fig.savefig(output / f"strategy_comparison_{safe_ticker}.png", dpi=160)
    plt.close(fig)


def run_analysis(args: argparse.Namespace) -> None:
    # Importación local: permite probar el motor matemático sin cargar yfinance.
    from market_analysis import download_prices, fee_usd, validate_dates

    start, end = validate_dates(args.start, args.end)
    if start and args.period:
        raise SystemExit("Utiliza --period o --start/--end, no ambos.")

    period = args.period or (None if start else "5y")
    tickers = list(dict.fromkeys(t.upper().strip() for t in args.tickers if t.strip()))
    if not tickers:
        raise SystemExit("Debes indicar al menos un ticker.")

    prices, downloaded_fx, histories, visible_start = download_prices(
        tickers, period=period, start=start, end=end
    )
    eurusd = args.eurusd if args.eurusd is not None else downloaded_fx
    if not np.isfinite(eurusd) or eurusd <= 0:
        raise RuntimeError(
            "No se pudo obtener EUR/USD. Repite con --eurusd (USD por EUR), por ejemplo --eurusd 1.08."
        )
    fee_one_way_usd = fee_usd(args.fee_eur, eurusd)

    args.output.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []
    curve_frames: list[pd.DataFrame] = []
    successful_tickers: list[str] = []

    for ticker, full_history in histories.items():
        logging.info("Calculando SMA y simulando %s...", ticker)
        positions = build_sma_positions(
            full_history, args.fast_window, args.slow_window
        )
        if visible_start is not None:
            positions = positions.loc[positions.index >= visible_start]
        if end is not None:
            positions = positions.loc[positions.index <= pd.Timestamp(end).normalize()]
        positions = positions.dropna()
        close = full_history.reindex(positions.index).dropna()
        positions = positions.reindex(close.index)

        if len(close) < 2:
            logging.warning(
                "%s: no tiene suficientes sesiones tras el calentamiento de medias (%d/%d).",
                ticker, args.fast_window, args.slow_window,
            )
            continue

        strategy_curve, strategy_metrics = simulate_equity_curve(
            close, positions, args.capital_usd, fee_one_way_usd
        )
        buy_hold_positions = pd.Series(1.0, index=close.index, name="position")
        benchmark_curve, benchmark_metrics = simulate_equity_curve(
            close, buy_hold_positions, args.capital_usd, fee_one_way_usd
        )

        period_label = f"{close.index[0].date()} a {close.index[-1].date()}"
        for strategy_name, metrics in (
            (f"SMA_{args.fast_window}_{args.slow_window}", strategy_metrics),
            ("BUY_AND_HOLD", benchmark_metrics),
        ):
            summary_rows.append(
                {"ticker": ticker, "periodo": period_label,
                 "estrategia": strategy_name, **metrics}
            )

        for strategy_name, curve in (
            (f"SMA_{args.fast_window}_{args.slow_window}", strategy_curve),
            ("BUY_AND_HOLD", benchmark_curve),
        ):
            exported = curve.reset_index()
            exported.insert(1, "ticker", ticker)
            exported.insert(2, "estrategia", strategy_name)
            curve_frames.append(exported)

        _save_comparison_plot(
            ticker, strategy_curve, benchmark_curve,
            args.fast_window, args.slow_window, args.output,
        )
        successful_tickers.append(ticker)

    if not summary_rows:
        raise RuntimeError(
            "No se pudo completar ningún backtest. Amplía el histórico o reduce las ventanas SMA."
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output / "strategy_summary.csv", index=False)
    pd.concat(curve_frames, ignore_index=True).to_csv(
        args.output / "strategy_equity_curves.csv", index=False
    )

    display_columns = [
        "ticker", "estrategia", "capital_final_usd", "rentabilidad_neta_pct",
        "rentabilidad_anualizada_pct", "volatilidad_anualizada_pct",
        "sharpe_sin_rf", "max_drawdown_pct", "operaciones_completas",
        "tiempo_en_mercado_pct", "comisiones_totales_usd",
    ]
    print("\n=== QUANT LAB · STRATEGY BACKTEST ===")
    print(summary[display_columns].round(3).to_string(index=False))
    print(f"\nActivos completados: {', '.join(successful_tickers)}")
    print(f"Comisión por transacción: ${fee_one_way_usd:.4f} (conversión EUR/USD utilizada: {eurusd:.5f})")
    print(f"Resultados guardados en: {args.output.resolve()}")
    print("La señal se retrasa una sesión; no hay posiciones cortas ni apalancamiento.")
    print("No incluye impuestos, spread, slippage ni dividendos distintos de los reflejados en precios ajustados.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtesting de cruce SMA long/cash frente a buy-and-hold."
    )
    parser.add_argument("--tickers", nargs="+", default=["AAPL", "ORCL", "PLTR", "UBS"])
    parser.add_argument("--period", choices=PERIOD_CHOICES, default=None)
    parser.add_argument("--start", default=None, help="Fecha inicial YYYY-MM-DD incluida.")
    parser.add_argument("--end", default=None, help="Fecha final YYYY-MM-DD incluida.")
    parser.add_argument("--fast-window", type=int, default=50, help="Ventana de SMA rápida.")
    parser.add_argument("--slow-window", type=int, default=200, help="Ventana de SMA lenta.")
    parser.add_argument("--capital-usd", type=float, default=85.0)
    parser.add_argument("--fee-eur", type=float, default=1.0)
    parser.add_argument("--eurusd", type=float, default=None, help="USD por EUR; por defecto, cambio descargado.")
    parser.add_argument("--output", type=Path, default=Path("results_strategy"))
    args = parser.parse_args()

    if args.capital_usd <= 0:
        parser.error("--capital-usd debe ser positivo.")
    if args.fee_eur < 0:
        parser.error("--fee-eur no puede ser negativo.")
    if args.eurusd is not None and args.eurusd <= 0:
        parser.error("--eurusd debe ser positivo.")
    if args.fast_window <= 0 or args.slow_window <= 0 or args.fast_window >= args.slow_window:
        parser.error("Las ventanas deben ser positivas y fast-window debe ser menor que slow-window.")
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_analysis(parse_args())


if __name__ == "__main__":
    main()
