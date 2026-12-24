"""Gráficos locales para los informes HTML."""
from pathlib import Path

import numpy as np
import pandas as pd


def plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save(plt, fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def simulated_paths(prices, config):
    """Muestra ilustrativa conjunta de trayectorias, con generador independiente."""
    logs = np.log(prices / prices.shift()).dropna(how="any").to_numpy()
    if len(logs) < 3:
        return
    rng = np.random.default_rng(np.random.SeedSequence([config["seed"], 98431]))
    mu = logs.mean(axis=0)
    cov = np.atleast_2d(np.cov(logs, rowvar=False))
    horizon = max(config["horizons"])
    n = len(prices.columns)
    # Limita únicamente la muestra gráfica. Las simulaciones de métricas mantienen su tamaño.
    paths = min(40, max(1, 1_000_000 // (horizon * n)))
    for model in config["models"]:
        if model == "gbm":
            increments = rng.multivariate_normal(mu, cov, size=(paths, horizon))
        elif model == "student_t":
            normal = rng.multivariate_normal(np.zeros(n), cov, size=(paths, horizon))
            df = config["student_df"]
            increments = mu + normal * np.sqrt((df - 2) / rng.chisquare(df, size=(paths, horizon, 1)))
        else:
            block = config["block_size"]
            if block > len(logs):
                continue
            starts = rng.integers(0, len(logs), size=(paths, (horizon + block - 1) // block))
            steps = np.arange(horizon)
            increments = logs[(starts[:, steps // block] + steps % block) % len(logs)]
        factors = np.concatenate([np.ones((paths, 1, n)), np.exp(np.cumsum(increments, axis=1))], axis=1)
        yield model, factors


def make_report_charts(folder: Path, tables: dict, config: dict, mc_prices=None):
    """Devuelve imágenes por ticker y sus títulos para colocarlas junto a las tablas."""
    plt = plotting()
    tickers = config["data"]["tickers"]
    images = {t: [] for t in tickers}

    def register(t, fig, filename, title):
        save(plt, fig, folder / filename)
        images[t].append((filename, title))

    for i, ticker in enumerate(tickers, 1):
        technical = tables.get("technical_" + ticker)
        if technical is not None and not technical.empty:
            fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
            technical[[c for c in technical if c == "close" or c.startswith(("sma_", "ema_"))]].plot(ax=axes[0])
            rsi = next((c for c in technical if c.startswith("rsi_") and c != "rsi_zona"), None)
            if rsi:
                technical[rsi].plot(ax=axes[1])
                for level in (config["technical"]["rsi_low"], config["technical"]["rsi_high"]):
                    axes[1].axhline(level, color="gray", linestyle="--")
                axes[1].set_ylim(0, 100)
            register(ticker, fig, f"technical_chart_{i:03}.png", "Precio, medias y RSI")
            bands = [c for c in ("close", "bollinger_mid", "bollinger_upper", "bollinger_lower") if c in technical]
            if len(bands) > 1:
                fig, ax = plt.subplots(figsize=(10, 4))
                technical[bands].plot(ax=ax)
                register(ticker, fig, f"bollinger_chart_{i:03}.png", "Bandas de Bollinger")
        for name, frame in tables.items():
            prefix = "backtest_" + ticker + "_"
            owners = [t for t in tickers if name.startswith("backtest_" + t + "_")]
            if owners and max(owners, key=len) != ticker:
                continue
            if name.startswith(prefix) and "equity" in frame and not frame.empty:
                fig, ax = plt.subplots(figsize=(9, 4))
                frame[[c for c in ("equity", "equity_buy_hold") if c in frame]].plot(ax=ax)
                strategy = name[len(prefix):]
                register(ticker, fig, f"backtest_chart_{i:03}_{len(images[ticker]):03}.png",
                         "Estrategia · " + strategy)
        hist = tables.get("monte_carlo_histograma")
        if hist is not None and "activo" in hist:
            selected = hist[hist["activo"] == ticker]
            for j, ((model, horizon), group) in enumerate(
                    selected.groupby(["modelo", "horizonte_sesiones"]), 1):
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.bar(group["limite_inferior"], group["frecuencia"],
                       width=group["limite_superior"] - group["limite_inferior"], align="edge")
                ax.set(xlabel="Retorno simulado", ylabel="Frecuencia")
                register(ticker, fig, f"mc_hist_{i:03}_{j:03}.png", f"Monte Carlo · {model} · {horizon} sesiones")
    if mc_prices is not None and len(mc_prices.columns) and "monte_carlo" in config["modules"]:
        for model, factors in simulated_paths(mc_prices, config["monte_carlo"]):
            for j, ticker in enumerate(mc_prices.columns):
                i = tickers.index(ticker) + 1
                fig, ax = plt.subplots(figsize=(9, 4))
                values = factors[:, :, j] * mc_prices[ticker].iloc[-1]
                ax.plot(values.T, alpha=.24, linewidth=.8)
                ax.plot(np.median(values, axis=0), color="black", linewidth=2, label="Mediana de la muestra")
                ax.set(xlabel="Sesiones futuras", ylabel="Precio simulado")
                ax.legend()
                register(ticker, fig, f"mc_paths_{i:03}_{model}.png",
                         f"Monte Carlo · trayectorias {model} · muestra ilustrativa")
    return images
