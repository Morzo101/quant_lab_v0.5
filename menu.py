#!/usr/bin/env python3
"""Menú interactivo para ejecutar los módulos de Quant Lab."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_TICKERS = "AAPL ORCL PLTR UBS"
PERIOD_CHOICES = ("1mo", "3mo", "6mo", "1y", "2y", "3y", "5y", "10y", "max")


def ask_text(prompt: str, default: str) -> str:
    value = input(f"{prompt} [{default}]: ").strip()
    return value or default


def ask_int(prompt: str, default: int, minimum: int = 1) -> int:
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if not raw:
            return default
        try:
            value = int(raw)
            if value >= minimum:
                return value
        except ValueError:
            pass
        print(f"Introduce un entero igual o superior a {minimum}.")


def ask_float(
    prompt: str,
    default: float,
    minimum: float = 0.0,
    allow_zero: bool = False,
) -> float:
    while True:
        raw = input(f"{prompt} [{default}]: ").strip().replace(",", ".")
        if not raw:
            return default
        try:
            value = float(raw)
            if value >= minimum and (allow_zero or value > 0):
                return value
        except ValueError:
            pass
        condition = f"mayor o igual que {minimum}" if allow_zero else f"mayor que {minimum}"
        print(f"Introduce un número válido {condition}.")


def ask_optional_float(prompt: str) -> float | None:
    while True:
        raw = input(f"{prompt} [automático]: ").strip().replace(",", ".")
        if not raw:
            return None
        try:
            value = float(raw)
            if value > 0:
                return value
        except ValueError:
            pass
        print("Introduce un número positivo o pulsa Enter para usar el cambio automático.")


def ask_tickers() -> list[str]:
    while True:
        raw = ask_text("Tickers separados por espacios", DEFAULT_TICKERS)
        tickers = list(dict.fromkeys(item.upper() for item in raw.split() if item))
        if tickers:
            return tickers
        print("Debes introducir al menos un ticker.")


def ask_period(default: str = "5y") -> str:
    choices = ", ".join(PERIOD_CHOICES)
    while True:
        value = input(f"Periodo ({choices}) [{default}]: ").strip().lower()
        if not value:
            return default
        if value in PERIOD_CHOICES:
            return value
        print("Periodo no válido. Elige uno de los valores indicados.")


def ask_history_arguments(default_period: str = "5y") -> list[str]:
    """Devuelve --period o --start/--end, nunca ambos."""
    use_dates = input("¿Utilizar fechas personalizadas? (s/N): ").strip().lower()
    if use_dates not in ("s", "si", "sí", "y", "yes"):
        return ["--period", ask_period(default_period)]

    while True:
        start = input("Fecha inicial YYYY-MM-DD: ").strip()
        if not start:
            print("La fecha inicial es obligatoria. Para usar un periodo, responde N.")
            continue
        end = input("Fecha final YYYY-MM-DD [última sesión disponible]: ").strip()
        arguments = ["--start", start]
        if end:
            arguments += ["--end", end]
        return arguments


def run_script(script_name: str, arguments: list[str]) -> None:
    script = ROOT / script_name
    if not script.is_file():
        print(f"\nERROR: no encuentro {script_name} en {ROOT}.")
        print("Coloca menu.py en la misma carpeta que los módulos de Quant Lab.")
        input("Pulsa Enter para volver al menú...")
        return

    command = [sys.executable, str(script), *arguments]
    print("\n" + "=" * 64)
    print("Ejecutando:")
    print(" ".join(repr(part) for part in command))
    print("=" * 64 + "\n")
    try:
        completed = subprocess.run(command, cwd=ROOT, check=False)
        if completed.returncode == 0:
            print("\nEjecución terminada correctamente.")
        else:
            print(f"\nEl programa terminó con código {completed.returncode}.")
            print("Revisa el error anterior; el menú seguirá disponible.")
    except KeyboardInterrupt:
        print("\nEjecución interrumpida por el usuario.")
    except OSError as exc:
        print(f"\nNo se pudo iniciar el programa: {exc}")
    input("\nPulsa Enter para volver al menú principal...")


def confirm_run() -> bool:
    answer = input("\n¿Iniciar el análisis? (S/n): ").strip().lower()
    return answer not in ("n", "no")


def market_analysis() -> None:
    print("\nANÁLISIS DE MERCADO · HISTÓRICO + INDICADORES + MONTE CARLO")
    print("Pulsa Enter para conservar cada valor predeterminado.")
    tickers = ask_tickers()
    args = ["--tickers", *tickers, *ask_history_arguments()]

    simulations = ask_int("Simulaciones Monte Carlo", 50_000, 100)
    capital = ask_float("Capital por activo (USD)", 85.0)
    fee = ask_float("Comisión por operación (EUR)", 1.0, 0.0, allow_zero=True)

    print("\nModelos: 1) GBM + Bootstrap  2) Solo GBM  3) Solo Bootstrap")
    method_choice = input("Modelo [1]: ").strip() or "1"
    methods = {
        "1": ["gbm", "bootstrap"],
        "2": ["gbm"],
        "3": ["bootstrap"],
    }.get(method_choice, ["gbm", "bootstrap"])
    if method_choice not in ("1", "2", "3"):
        print("Opción no válida; se utilizarán GBM y Bootstrap.")

    horizons_raw = ask_text("Horizontes Monte Carlo en meses", "1 3 6 12 24")
    try:
        horizons = sorted(set(int(value) for value in horizons_raw.split()))
        if not horizons or any(value <= 0 for value in horizons):
            raise ValueError
    except ValueError:
        print("Horizontes no válidos; se utilizarán 1 3 6 12 24.")
        horizons = [1, 3, 6, 12, 24]

    seed = ask_int("Semilla aleatoria", 42, 0)
    chunk_size = ask_int("Tamaño de bloque de simulación", 2000, 1)
    output = ask_text("Carpeta de resultados", "results")
    fx = ask_optional_float("Cambio USD por EUR")

    args += [
        "--sims", str(simulations), "--capital-usd", str(capital),
        "--fee-eur", str(fee), "--methods", *methods,
        "--horizons", *[str(value) for value in horizons],
        "--seed", str(seed), "--chunk-size", str(chunk_size),
        "--output", output,
    ]
    if fx is not None:
        args += ["--eurusd", str(fx)]

    print("\nConfiguración:")
    print(f"  Tickers: {', '.join(tickers)}")
    print(f"  Modelos: {', '.join(methods)}")
    print(f"  Simulaciones por modelo: {simulations:,}")
    print(f"  Horizontes: {horizons} meses")
    print(f"  Capital por activo: {capital} USD | Comisión: {fee} EUR")
    print(f"  Salida: {output}")
    if confirm_run():
        run_script("market_analysis.py", args)
    else:
        print("Análisis cancelado.")


def buy_and_hold_backtest() -> None:
    print("\nBACKTESTING HISTÓRICO · BUY & HOLD")
    print("Compara una compra inicial y una venta al final del horizonte.")
    tickers = ask_tickers()
    print("\nPeriodo: 1) Único  2) Varios horizontes en años  3) Fechas personalizadas")
    mode = input("Modalidad [2]: ").strip() or "2"
    args = ["--tickers", *tickers]

    if mode == "1":
        args += ["--period", ask_period()]
    elif mode == "2":
        raw = ask_text("Horizontes en años separados por espacios", "1 2 3 5")
        try:
            years = sorted(set(int(value) for value in raw.split()))
            if not years or any(value <= 0 for value in years):
                raise ValueError
        except ValueError:
            print("Horizontes no válidos; se utilizarán 1 2 3 5.")
            years = [1, 2, 3, 5]
        args += ["--years", *[str(value) for value in years]]
    elif mode == "3":
        args += ask_history_arguments()
    else:
        print("Modalidad no válida; se utilizarán 1, 2, 3 y 5 años.")
        args += ["--years", "1", "2", "3", "5"]

    capital = ask_float("Capital invertido por activo (USD)", 85.0)
    fee = ask_float("Comisión por operación (EUR)", 1.0, 0.0, allow_zero=True)
    fx = ask_optional_float("Cambio USD por EUR")
    output = ask_text("Carpeta de resultados", "results_backtest")
    args += ["--capital-usd", str(capital), "--fee-eur", str(fee), "--output", output]
    if fx is not None:
        args += ["--eurusd", str(fx)]

    print(f"\nTickers: {', '.join(tickers)} | Capital: {capital} USD | Comisión: {fee} EUR")
    print(f"Salida: {output}")
    if confirm_run():
        run_script("backtesting.py", args)
    else:
        print("Backtesting cancelado.")


def strategy_backtest() -> None:
    print("\nBACKTESTING DE ESTRATEGIA · CRUCE DE MEDIAS MÓVILES")
    print("Estrategia long/cash: compra cuando SMA rápida > SMA lenta; sale en caso contrario.")
    print("La señal se aplica con un retraso de una sesión para evitar anticipación de datos.")
    tickers = ask_tickers()
    args = ["--tickers", *tickers, *ask_history_arguments()]

    while True:
        fast = ask_int("Ventana SMA rápida", 50, 1)
        slow = ask_int("Ventana SMA lenta", 200, 2)
        if fast < slow:
            break
        print("La ventana rápida debe ser menor que la lenta.")

    capital = ask_float("Capital inicial por activo (USD)", 85.0)
    fee = ask_float("Comisión por transacción (EUR)", 1.0, 0.0, allow_zero=True)
    fx = ask_optional_float("Cambio USD por EUR")
    output = ask_text("Carpeta de resultados", "results_strategy")
    args += [
        "--fast-window", str(fast), "--slow-window", str(slow),
        "--capital-usd", str(capital), "--fee-eur", str(fee), "--output", output,
    ]
    if fx is not None:
        args += ["--eurusd", str(fx)]

    print(f"\nTickers: {', '.join(tickers)} | SMA: {fast}/{slow}")
    print(f"Capital: {capital} USD | Comisión: {fee} EUR | Salida: {output}")
    print("La comparación Buy & Hold utiliza las mismas fechas y comisiones.")
    if confirm_run():
        run_script("strategy_backtesting.py", args)
    else:
        print("Backtesting cancelado.")


def show_menu() -> None:
    print("\n" + "=" * 68)
    print("                            QUANT LAB")
    print("                 QUANTITATIVE RESEARCH PLATFORM")
    print("=" * 68)
    print("\n  FUNCIONES DISPONIBLES")
    print("  1. Análisis de mercado: riesgo, indicadores y Monte Carlo")
    print("  2. Backtesting histórico: Buy & Hold")
    print("  3. Backtesting de estrategia: cruce SMA vs Buy & Hold")
    print("\n  EN LA HOJA DE RUTA")
    print("  4. Análisis fundamental                         [FUTURO]")
    print("  5. Optimización de carteras                     [FUTURO]")
    print("  6. Análisis cuantitativo completo               [DEEP RESEARCH · FUTURO]")
    print("\n  0. Salir")
    print("-" * 68)


def show_deep_research_roadmap() -> None:
    print("\n" + "=" * 68)
    print("ANÁLISIS CUANTITATIVO COMPLETO · DEEP RESEARCH")
    print("=" * 68)
    print("Será un flujo de investigación exhaustivo, no una simple simulación más larga.")
    print("Bloques previstos:")
    print("  • Validación, limpieza y trazabilidad de datos y eventos corporativos")
    print("  • Estadística descriptiva, riesgo, correlaciones y regímenes de mercado")
    print("  • Análisis fundamental, valoración y comparación sectorial")
    print("  • Indicadores y estrategias técnicas con costes realistas")
    print("  • Monte Carlo intensivo, sensibilidad y escenarios adversos")
    print("  • Backtesting con validación walk-forward y pruebas fuera de muestra")
    print("  • Optimización de cartera, restricciones y control del riesgo")
    print("  • Stress tests, robustez, benchmark y detección de sobreajuste")
    print("  • Informe reproducible con datos, parámetros, tablas y gráficos")
    print("\nEsta opción todavía no ejecuta cálculos. Se construirá por módulos validados.")
    print("Más CPU/RAM no garantiza un análisis mejor: importan los datos y la metodología.")
    input("\nPulsa Enter para volver al menú...")


def main() -> None:
    actions = {
        "1": market_analysis,
        "2": buy_and_hold_backtest,
        "3": strategy_backtest,
    }
    while True:
        show_menu()
        choice = input("Selecciona una opción: ").strip()
        if choice in actions:
            actions[choice]()
        elif choice in ("4", "5"):
            feature = "análisis fundamental" if choice == "4" else "optimización de carteras"
            print(f"\nEl módulo de {feature} todavía no está implementado.")
            input("Pulsa Enter para volver al menú...")
        elif choice == "6":
            show_deep_research_roadmap()
        elif choice == "0":
            print("\nCerrando Quant Lab.")
            break
        else:
            print("\nOpción no válida.")
            input("Pulsa Enter para continuar...")


if __name__ == "__main__":
    main()
