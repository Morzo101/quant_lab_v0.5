#!/usr/bin/env python3
"""
Quant Lab multiactivo: AAPL, ORCL, PLTR y UBS.
Datos ajustados descargados mediante yfinance. Modelos GBM y bootstrap histórico
multivariante (muestreo de filas sincronizadas para preservar correlaciones).

IMPORTANTE:
- Es un laboratorio educativo/de investigación, no una recomendación de inversión.
- Los resultados dependen del periodo histórico y de los supuestos del modelo.
- No incluye impuestos, spread, slippage ni posibles comisiones de cambio del bróker.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

TRADING_DAYS = 252
DEFAULT_TICKERS = ["AAPL", "ORCL", "PLTR", "UBS"]
DEFAULT_HORIZONS = [1, 3, 6, 12, 24]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quant Lab multiactivo: histórico, riesgo y Monte Carlo."
    )
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--period", default="5y",
                        choices=["1y", "2y", "3y", "5y", "10y", "max"])
    parser.add_argument("--sims", type=int, default=50_000)
    parser.add_argument("--capital-usd", type=float, default=85.0,
                        help="Capital asignado a cada acción individual y al portfolio.")
    parser.add_argument("--fee-eur", type=float, default=1.0,
                        help="Comisión por operación, expresada en EUR.")
    parser.add_argument("--eurusd", type=float, default=None,
                        help="USD por EUR. Si se omite, intenta descargar EURUSD=X.")
    parser.add_argument("--horizons", nargs="+", type=int, default=DEFAULT_HORIZONS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--fan-horizon", type=int, default=12)
    return parser.parse_args()


def download_prices(tickers: List[str], period: str) -> Tuple[pd.DataFrame, float]:
    logging.info("Descargando precios ajustados: %s (%s)", ", ".join(tickers), period)
    raw = yf.download(
        tickers=tickers,
        period=period,
        interval="1d",
        auto_adjust=True,
        group_by="column",
        progress=False,
        threads=True,
    )
    if raw.empty:
        raise RuntimeError("Yahoo Finance no devolvió datos. Comprueba conexión y tickers.")

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        field = "Close" if "Close" in level0 else level0[0]
        prices = raw[field].copy()
    else:
        # Descarga de un solo ticker
        col = "Close" if "Close" in raw.columns else raw.columns[0]
        prices = raw[[col]].rename(columns={col: tickers[0]})

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    # Normaliza nombres y conserva solo los tickers solicitados.
    prices.columns = [str(c) for c in prices.columns]
    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        raise RuntimeError(
            f"No se han encontrado datos para: {missing}. "
            "Comprueba los símbolos en Yahoo Finance."
        )
    prices = prices[tickers].apply(pd.to_numeric, errors="coerce")
    prices = prices.dropna(how="all").ffill().dropna()

    # Tipo de cambio: Yahoo EURUSD=X expresa USD por EUR.
    fx = np.nan
    try:
        fx_data = yf.download("EURUSD=X", period="5d", interval="1d",
                              auto_adjust=True, progress=False)
        if not fx_data.empty:
            if isinstance(fx_data.columns, pd.MultiIndex):
                fx_series = fx_data["Close"].iloc[:, 0]
            else:
                fx_series = fx_data["Close"]
            fx = float(fx_series.dropna().iloc[-1])
    except Exception as exc:
        logging.warning("No se pudo descargar EUR/USD: %s", exc)

    return prices, fx


def calculate_metrics(prices: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    returns = prices.pct_change().dropna()
    rows = []
    for ticker in prices.columns:
        r = returns[ticker].dropna()
        wealth = (1 + r).cumprod()
        drawdown = wealth / wealth.cummax() - 1
        ann_return = (prices[ticker].iloc[-1] / prices[ticker].iloc[0]) ** (
            TRADING_DAYS / max(len(r), 1)
        ) - 1
        vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
        sharpe = (r.mean() * TRADING_DAYS) / vol if vol > 0 else np.nan
        downside = r[r < 0].std(ddof=1) * np.sqrt(TRADING_DAYS)
        sortino = (r.mean() * TRADING_DAYS) / downside if downside > 0 else np.nan
        rows.append({
            "ticker": ticker,
            "precio_inicial_usd": prices[ticker].iloc[0],
            "precio_final_usd": prices[ticker].iloc[-1],
            "rentabilidad_total_pct": (prices[ticker].iloc[-1] / prices[ticker].iloc[0] - 1) * 100,
            "rentabilidad_anualizada_pct": ann_return * 100,
            "volatilidad_anualizada_pct": vol * 100,
            "sharpe_sin_rf": sharpe,
            "sortino_aprox_sin_rf": sortino,
            "max_drawdown_pct": drawdown.min() * 100,
            "observaciones_diarias": len(r),
        })
    return returns, pd.DataFrame(rows)


def fee_usd(fee_eur: float, eurusd: float) -> float:
    return fee_eur * eurusd


def net_result(final_price: np.ndarray, initial_price: float,
               capital: float, fee_round_trip_usd: float) -> np.ndarray:
    """ROI neto sobre desembolso inicial, con fracciones y dos comisiones."""
    shares = capital / initial_price
    initial_outlay = capital + fee_round_trip_usd / 2
    proceeds = shares * final_price - fee_round_trip_usd / 2
    return (proceeds / initial_outlay - 1.0) * 100.0


def simulate_terminal_chunked(
    returns: pd.DataFrame,
    prices: pd.DataFrame,
    horizons: List[int],
    n_sims: int,
    method: str,
    rng: np.random.Generator,
    capital: float,
    round_trip_fee_usd: float,
    chunk_size: int,
) -> Tuple[pd.DataFrame, Dict[int, np.ndarray]]:
    """Simula conjuntamente los activos por bloques; mantiene correlaciones."""
    tickers = list(prices.columns)
    hist = returns[tickers].to_numpy(dtype=float)
    n_obs, n_assets = hist.shape
    if n_obs < 30:
        raise RuntimeError("Hay menos de 30 rendimientos diarios; histórico insuficiente.")

    results = []
    terminal_store: Dict[int, np.ndarray] = {
        h: np.empty((n_sims, n_assets), dtype=float) for h in horizons
    }

    for horizon in horizons:
        days = max(1, int(round(horizon * TRADING_DAYS / 12)))
        offset = 0
        while offset < n_sims:
            batch = min(chunk_size, n_sims - offset)
            if method == "gbm":
                mu = hist.mean(axis=0)
                cov = np.cov(hist, rowvar=False)
                # Para un ticker, np.cov devuelve escalar: convertir a matriz.
                cov = np.atleast_2d(cov)
                sampled = rng.multivariate_normal(mu, cov, size=(batch, days))
            elif method == "bootstrap":
                idx = rng.integers(0, n_obs, size=(batch, days))
                sampled = hist[idx, :]
            else:
                raise ValueError(f"Modelo desconocido: {method}")

            cumulative = np.exp(np.sum(sampled, axis=1))
            final_prices = prices.iloc[-1].to_numpy()[None, :] * cumulative
            terminal_store[horizon][offset:offset + batch, :] = final_prices
            offset += batch

        for j, ticker in enumerate(tickers):
            roi = net_result(
                terminal_store[horizon][:, j],
                float(prices[ticker].iloc[-1]),
                capital,
                round_trip_fee_usd,
            )
            results.append({
                "modelo": method,
                "horizonte_meses": horizon,
                "ticker": ticker,
                "simulaciones": n_sims,
                "rentabilidad_media_neta_pct": np.mean(roi),
                "rentabilidad_mediana_neta_pct": np.median(roi),
                "probabilidad_perdida_pct": np.mean(roi < 0) * 100,
                "percentil_5_neto_pct": np.percentile(roi, 5),
                "percentil_95_neto_pct": np.percentile(roi, 95),
                "VaR_95_perdida_pct": max(0.0, -np.percentile(roi, 5)),
                "CVaR_95_perdida_pct": max(0.0, -np.mean(roi[roi <= np.percentile(roi, 5)])),
                "sharpe_terminal_aprox": (
                    np.mean(roi) / np.std(roi, ddof=1) if np.std(roi, ddof=1) > 0 else np.nan
                ),
                "probabilidad_superar_comisiones_y_ganar_pct": np.mean(roi > 0) * 100,
            })
    return pd.DataFrame(results), terminal_store


def simulate_fan_paths(
    returns: pd.DataFrame,
    prices: pd.DataFrame,
    ticker: str,
    horizon_months: int,
    n_sims: int,
    method: str,
    rng: np.random.Generator,
) -> np.ndarray:
    hist = returns.to_numpy(dtype=float)
    n_obs, n_assets = hist.shape
    col = list(returns.columns).index(ticker)
    days = max(1, int(round(horizon_months * TRADING_DAYS / 12)))
    paths = np.empty((n_sims, days + 1), dtype=float)
    paths[:, 0] = float(prices[ticker].iloc[-1])
    mu = hist.mean(axis=0)
    cov = np.atleast_2d(np.cov(hist, rowvar=False))

    # Bloques para limitar memoria.
    batch_size = 2000
    for start in range(0, n_sims, batch_size):
        end = min(start + batch_size, n_sims)
        batch = end - start
        if method == "gbm":
            sampled = rng.multivariate_normal(mu, cov, size=(batch, days))
        else:
            idx = rng.integers(0, n_obs, size=(batch, days))
            sampled = hist[idx, :]
        log_path = np.cumsum(sampled[:, :, col], axis=1)
        paths[start:end, 1:] = paths[start:end, [0]] * np.exp(log_path)
    return paths


def save_plots(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    mc_results: pd.DataFrame,
    terminal: Dict[Tuple[str, int], np.ndarray],
    eurusd: float,
    capital: float,
    fee_eur: float,
    output: Path,
    fan_horizon: int,
    fan_paths: Dict[Tuple[str, str], np.ndarray],
):
    output.mkdir(parents=True, exist_ok=True)

    # 1. Histórico normalizado.
    normalized = prices / prices.iloc[0] * 100
    ax = normalized.plot(figsize=(12, 6), linewidth=1.8)
    ax.set_title("Rendimiento histórico normalizado (base 100)")
    ax.set_ylabel("Índice (100 = inicio del periodo)")
    ax.set_xlabel("Fecha")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output / "01_historico_normalizado.png", dpi=160)
    plt.close()

    # 2. Matriz de correlación.
    corr = returns.corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr.columns)), corr.columns)
    ax.set_yticks(range(len(corr.index)), corr.index)
    ax.set_title("Correlación de rendimientos diarios")
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=ax, label="Correlación")
    plt.tight_layout()
    plt.savefig(output / "02_correlaciones.png", dpi=160)
    plt.close()

    # 3. Comparación de volatilidad y rentabilidad histórica.
    annual_ret = (prices.iloc[-1] / prices.iloc[0]) ** (
        TRADING_DAYS / len(returns)
    ) - 1
    annual_vol = returns.std() * np.sqrt(TRADING_DAYS)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(annual_vol * 100, annual_ret * 100, s=90)
    for ticker in prices.columns:
        ax.annotate(ticker, (annual_vol[ticker] * 100, annual_ret[ticker] * 100),
                    xytext=(6, 6), textcoords="offset points")
    ax.set_title("Rentabilidad anualizada vs. volatilidad histórica")
    ax.set_xlabel("Volatilidad anualizada (%)")
    ax.set_ylabel("Rentabilidad anualizada (%)")
    ax.axhline(0, linewidth=0.8, alpha=0.5)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output / "03_riesgo_rentabilidad_historica.png", dpi=160)
    plt.close()

    # 4. Distribuciones terminales por modelo y horizonte de 12 meses.
    fig, ax = plt.subplots(figsize=(12, 6))
    for (model, horizon), final_matrix in terminal.items():
        if horizon != 12:
            continue
        for j, ticker in enumerate(prices.columns):
            roi = net_result(
                final_matrix[:, j], float(prices[ticker].iloc[-1]),
                capital, 2 * fee_eur * eurusd
            )
            ax.hist(roi, bins=100, density=True, histtype="step",
                    linewidth=1.5, label=f"{ticker} · {model}")
    ax.axvline(0, color="black", linestyle="--", linewidth=1,
               label="Equilibrio neto")
    ax.set_title("Distribución de rentabilidad neta simulada a 12 meses")
    ax.set_xlabel("Rentabilidad neta sobre desembolso inicial (%)")
    ax.set_ylabel("Densidad")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(output / "04_distribuciones_12m.png", dpi=160)
    plt.close()

    # 5. Trayectorias y bandas fan chart, una figura por ticker/modelo.
    for (ticker, model), paths in fan_paths.items():
        x = np.arange(paths.shape[1])
        p5, p25, p50, p75, p95 = np.percentile(
            paths, [5, 25, 50, 75, 95], axis=0
        )
        fig, ax = plt.subplots(figsize=(12, 6))
        # Muestra solo 100 caminos para mantener legibilidad.
        for i in range(min(100, len(paths))):
            ax.plot(x, paths[i], alpha=0.07, linewidth=0.7)
        ax.fill_between(x, p5, p95, alpha=0.13, label="Percentiles 5–95")
        ax.fill_between(x, p25, p75, alpha=0.22, label="Percentiles 25–75")
        ax.plot(x, p50, linewidth=2, label="Mediana")
        ax.axhline(paths[0, 0], linestyle=":", color="black",
                   label="Precio inicial")
        ax.set_title(f"{ticker}: trayectorias Monte Carlo {model} ({fan_horizon} meses)")
        ax.set_xlabel("Días bursátiles")
        ax.set_ylabel("Precio simulado (USD)")
        ax.legend()
        ax.grid(alpha=0.2)
        plt.tight_layout()
        safe_name = ticker.replace(".", "_")
        plt.savefig(output / f"05_trayectorias_{safe_name}_{model.lower()}.png", dpi=150)
        plt.close()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.sims < 100:
        raise SystemExit("--sims debe ser al menos 100.")
    if args.capital_usd <= 0 or args.fee_eur < 0:
        raise SystemExit("Capital debe ser positivo y la comisión no negativa.")
    if any(h <= 0 for h in args.horizons):
        raise SystemExit("Todos los horizontes deben ser positivos.")

    tickers = list(dict.fromkeys([t.upper() for t in args.tickers]))
    prices, downloaded_fx = download_prices(tickers, args.period)
    eurusd = args.eurusd if args.eurusd is not None else downloaded_fx
    if not np.isfinite(eurusd) or eurusd <= 0:
        raise RuntimeError(
            "No se pudo obtener EUR/USD. Vuelve a ejecutar indicando --eurusd "
            "(USD por EUR), por ejemplo --eurusd 1.08."
        )
    fee_one_way_usd = fee_usd(args.fee_eur, eurusd)
    round_trip_fee_usd = 2 * fee_one_way_usd

    returns, historical_metrics = calculate_metrics(prices)
    args.output.mkdir(parents=True, exist_ok=True)
    prices.to_csv(args.output / "precios_ajustados.csv")
    returns.to_csv(args.output / "rendimientos_diarios.csv")
    historical_metrics.to_csv(args.output / "metricas_historicas.csv", index=False)

    logging.info("EUR/USD usado: %.5f USD por EUR", eurusd)
    logging.info("Comisión por lado: $%.4f; ida y vuelta: $%.4f",
                 fee_one_way_usd, round_trip_fee_usd)

    all_results = []
    terminal_for_plot = {}
    fan_paths = {}
    for model in ["gbm", "bootstrap"]:
        logging.info("Ejecutando modelo %s", model.upper())
        # Semillas independientes y reproducibles por modelo.
        seed_offset = 0 if model == "gbm" else 10_000
        rng = np.random.default_rng(args.seed + seed_offset)
        mc, terminal_by_horizon = simulate_terminal_chunked(
            returns, prices, args.horizons, args.sims, model, rng,
            args.capital_usd, round_trip_fee_usd, args.chunk_size
        )
        all_results.append(mc)
        for h, matrix in terminal_by_horizon.items():
            terminal_for_plot[(model, h)] = matrix

        fan_rng = np.random.default_rng(args.seed + seed_offset + 99)
        for ticker in tickers:
            fan_paths[(ticker, model)] = simulate_fan_paths(
                returns, prices, ticker, args.fan_horizon,
                min(args.sims, 10_000), model, fan_rng
            )

    mc_results = pd.concat(all_results, ignore_index=True)
    mc_results.to_csv(args.output / "resultados_monte_carlo.csv", index=False)

    # Comparación simple de cartera equiponderada: se simula con los mismos
    # shocks conjuntos; costes de entrada/salida aplicados a la cartera total.
    # Para mantener el proyecto transparente, se reporta aparte en una versión
    # posterior; aquí se entrega comparación homogénea por activo.

    save_plots(
        prices, returns, mc_results, terminal_for_plot,
        eurusd, args.capital_usd, args.fee_eur, args.output,
        args.fan_horizon, fan_paths
    )

    print("\n=== MÉTRICAS HISTÓRICAS ===")
    print(historical_metrics.round(3).to_string(index=False))
    print("\n=== MONTE CARLO (primeras filas) ===")
    print(mc_results.head(12).round(3).to_string(index=False))
    print(f"\nResultados guardados en: {args.output.resolve()}")
    print("Nota: no incluye impuestos, spread, slippage ni otros costes del bróker.")


if __name__ == "__main__":
    main()
