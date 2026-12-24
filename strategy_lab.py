"""Laboratorio de estrategias con selección temporal y costes de ejecución."""
import numpy as np
import pandas as pd

from quantitative_engines import simulate_strategy, strategy_signal


def evaluate_lab(prices, backtest, windows, days=252):
    """Selecciona en entrenamiento y evalúa cada tramo posterior sin reajustarlo."""
    signals = {s: strategy_signal(prices, s, backtest) for s in backtest["strategies"]}
    valid = pd.concat(signals, axis=1).dropna().index
    train, test = windows["train"], windows["test"]
    if len(valid) < train + test + 1:
        raise ValueError(f"El laboratorio requiere {train + test + 1} sesiones tras el calentamiento.")
    p = prices.loc[valid]
    signals = {s: v.loc[valid] for s, v in signals.items()}
    folds, candidates, equity_parts = [], [], []
    capital = backtest["capital"]
    current = capital
    for start in range(train, len(p) - test + 1, test):
        training = p.iloc[start - train:start]
        scores = []
        for strategy, signal in signals.items():
            try:
                _, metrics = simulate_strategy(training, signal.loc[training.index], backtest, days)
                score = metrics["sharpe_sin_rf"]
                if np.isfinite(score):
                    scores.append((score, strategy))
            except ValueError:
                continue
        if not scores:
            continue
        score, winner = max(scores, key=lambda x: x[0])
        # Una sesión previa permite ejecutar la señal conocida al cierre anterior.
        segment = p.iloc[start - 1:start + test]
        curve, result = simulate_strategy(segment, signals[winner].loc[segment.index],
                                          {**backtest, "capital": current}, days)
        curve = curve.iloc[1:].copy()
        current = float(curve.equity.iloc[-1])
        equity_parts.append(curve[["equity"]])
        folds.append({"inicio": str(p.index[start]), "fin": str(p.index[start + test - 1]),
                      "ganador": winner, "sharpe_train": score, **result})
    if not folds:
        raise ValueError("No hay tramos válidos para evaluar.")
    # Reserva final independiente de la selección realizada en entrenamiento.
    training, segment = p.iloc[-test - train - 1:-test], p.iloc[-test - 1:]
    for strategy, signal in signals.items():
        try:
            _, ins = simulate_strategy(training, signal.loc[training.index], backtest, days)
            _, out = simulate_strategy(segment, signal.loc[segment.index], backtest, days)
            candidates.append({"estrategia": strategy, "sharpe_train": ins["sharpe_sin_rf"],
                               "brecha_sharpe_train_test": ins["sharpe_sin_rf"] - out["sharpe_sin_rf"],
                               **{"test_" + k: v for k, v in out.items()}})
        except ValueError as exc:
            candidates.append({"estrategia": strategy, "error": str(exc)})
    return {"tramos": pd.DataFrame(folds), "candidatos": pd.DataFrame(candidates),
            "equity": pd.concat(equity_parts)}
