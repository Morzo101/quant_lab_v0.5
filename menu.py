#!/usr/bin/env python3
"""
Menú interactivo de Quant Lab.

"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DEFAULT_TICKERS = "AAPL ORCL PLTR UBS"
PERIOD_CHOICES = ("1mo", "3mo", "6mo", "1y", "2y", "3y", "5y", "10y", "max")


def ask_text(prompt: str, default: str) -> str:
    """Pide texto; Enter conserva el valor predeterminado."""
    value = input(f"{prompt} [{default}]: ").strip()
    return value or default


def ask_int(prompt: str, default: int, minimum: int = 1) -> int:
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if not raw:
            return default
        try:
            value = int(raw)
            if value < minimum:
                raise ValueError
            return value
        except ValueError:
            print(f"Introduce un número entero igual o superior a {minimum}.")


def ask_float(prompt: str, default: float, minimum: float = 0.0,
              allow_zero: bool = False) -> float:
    while True:
        raw = input(f"{prompt} [{default}]: ").strip().replace(",", ".")
        if not raw:
            return default
        try:
            value = float(raw)
            if value < minimum or (not allow_zero and value == 0):
                raise ValueError
            return value
        except ValueError:
            condition = f"mayor o igual que {minimum}" if allow_zero else f"mayor que {minimum}"
            print(f"Introduce un número válido {condition}.")


def ask_optional_float(prompt: str) -> float | None:
    while True:
        raw = input(f"{prompt} [automático]: ").strip().replace(",", ".")
        if not raw:
            return None
        try:
            value = float(raw)
            if value <= 0:
                raise ValueError
            return value
        except ValueError:
            print("Introduce un número positivo o pulsa Enter para usar el valor automático.")


def ask_period(default: str = "5y") -> str:
    choices = ", ".join(PERIOD_CHOICES)
    while True:
        value = input(f"Periodo histórico ({choices}) [{default}]: ").strip().lower()
        if not value:
            return default
        if value in PERIOD_CHOICES:
            return value
        print("Periodo no válido. Elige uno de los valores indicados.")


def ask_tickers() -> list[str]:
    while True:
        raw = ask_text("Activos/tickers separados por espacios", DEFAULT_TICKERS)
        tickers = list(dict.fromkeys(part.upper() for part in raw.split() if part))
        if tickers:
            return tickers
        print("Debes introducir al menos un ticker.")


def ask_date_window() -> tuple[str | None, str | None]:
    print("\nFechas personalizadas: introduce ambas fechas o deja las dos vacías.")
    while True:
        start = input("Fecha inicial YYYY-MM-DD [usar periodo]: ").strip()
        if not start:
            end = input("Fecha final YYYY-MM-DD [hoy]: ").strip()
            if end:
                print("Para utilizar una fecha final personalizada también necesitas una fecha inicial.")
                continue
            return None, None
        end = input("Fecha final YYYY-MM-DD [hoy]: ").strip()
        return start, end or None


def run_script(script_name: str, arguments: list[str]) -> None:
    script = ROOT / script_name
    if not script.is_file():
        print(f"\nERROR: no encuentro {script_name} en {ROOT}")
        print("Coloca menu.py en la misma carpeta que los programas del proyecto.")
        return

    command = [sys.executable, str(script), *arguments]
    print("\n" + "=" * 58)
    print("Ejecutando:")
    print(" ".join(repr(part) for part in command))
    print("=" * 58 + "\n")

    try:
        completed = subprocess.run(command, cwd=ROOT, check=False)
        if completed.returncode == 0:
            print("\nAnálisis terminado correctamente.")
        else:
            print(f"\nEl programa terminó con código {completed.returncode}.")
            print("Revisa el mensaje de error anterior; el menú sigue disponible.")
    except KeyboardInterrupt:
        print("\nEjecución interrumpida por el usuario.")
    except OSError as exc:
        print(f"\nNo se pudo iniciar el programa: {exc}")

    input("\nPulsa Enter para volver al menú principal...")


def market_analysis() -> None:
    print("\n" + "=" * 58)
    print("ANÁLISIS DE MERCADO · HISTÓRICO + INDICADORES + MONTE CARLO")
    print("Pulsa Enter en cualquier pregunta para conservar el valor indicado.")
    print("=" * 58)

    tickers = ask_tickers()
    use_dates = input("¿Utilizar fechas personalizadas? (s/N): ").strip().lower()
    args: list[str] = ["--tickers", *tickers]

    if use_dates in ("s", "si", "sí", "y", "yes"):
        start, end = ask_date_window()
        if start:
            args += ["--start", start]
            if end:
                args += ["--end", end]
    else:
        args += ["--period", ask_period("5y")]

    simulations = ask_int("Número de simulaciones Monte Carlo", 50_000, 100)
    capital = ask_float("Capital por activo (USD)", 85.0)
    fee = ask_float("Comisión por operación (EUR)", 1.0, 0.0, allow_zero=True)

    print("\nModelos disponibles:")
    print("  1. GBM y Bootstrap (recomendado)")
    print("  2. Solo GBM")
    print("  3. Solo Bootstrap")
    method_choice = input("Selecciona modelo [1]: ").strip() or "1"
    methods = {
        "1": ["gbm", "bootstrap"],
        "2": ["gbm"],
        "3": ["bootstrap"],
    }.get(method_choice)
    if methods is None:
        print("Opción no válida; se utilizarán ambos modelos.")
        methods = ["gbm", "bootstrap"]

    horizons_raw = ask_text("Horizontes de simulación en meses", "1 3 6 12 24")
    try:
        horizons = sorted(set(int(x) for x in horizons_raw.split()))
        if not horizons or any(x <= 0 for x in horizons):
            raise ValueError
    except ValueError:
        print("Horizontes no válidos; se utilizarán 1 3 6 12 24.")
        horizons = [1, 3, 6, 12, 24]

    seed = ask_int("Semilla aleatoria (para reproducibilidad)", 42, 0)
    chunk_size = ask_int("Tamaño de bloque de simulación", 2000, 1)
    output = ask_text("Carpeta de resultados", "results")

    args += [
        "--sims", str(simulations),
        "--capital-usd", str(capital),
        "--fee-eur", str(fee),
        "--methods", *methods,
        "--horizons", *[str(x) for x in horizons],
        "--seed", str(seed),
        "--chunk-size", str(chunk_size),
        "--output", output,
    ]

    fx = ask_optional_float("Tipo de cambio USD por EUR (vacío = descargar)")
    if fx is not None:
        args += ["--eurusd", str(fx)]

    print("\nResumen de configuración:")
    print(f"  Activos: {', '.join(tickers)}")
    print(f"  Histórico: {'fechas personalizadas' if '--start' in args else args[args.index('--period') + 1]}")
    print(f"  Simulaciones: {simulations:,}")
    print(f"  Modelos: {', '.join(methods)}")
    print(f"  Horizontes: {horizons} meses")
    print(f"  Capital por activo: {capital} USD")
    print(f"  Comisión: {fee} EUR por operación")
    print(f"  Resultados: {output}")

    if input("\n¿Iniciar el análisis? (S/n): ").strip().lower() in ("n", "no"):
        print("Análisis cancelado.")
        input("\nPulsa Enter para volver al menú...")
        return
    run_script("main.py", args)


def buy_and_hold_backtest() -> None:
    print("\n" + "=" * 58)
    print("BACKTESTING HISTÓRICO · BUY & HOLD")
    print("Simula una compra al inicio y una venta al final del periodo.")
    print("=" * 58)

    tickers = ask_tickers()
    print("\n¿Cómo quieres definir el periodo?")
    print("  1. Periodo único (por ejemplo, 5y)")
    print("  2. Varios horizontes en años (por defecto: 1, 2, 3 y 5)")
    mode = input("Selecciona modalidad [2]: ").strip() or "2"

    args: list[str] = ["--tickers", *tickers]
    if mode == "1":
        args += ["--period", ask_period("5y")]
    elif mode == "2":
        years_raw = ask_text("Horizontes en años separados por espacios", "1 2 3 5")
        try:
            years = sorted(set(int(x) for x in years_raw.split()))
            if not years or any(x <= 0 for x in years):
                raise ValueError
        except ValueError:
            print("Horizontes no válidos; se utilizarán 1 2 3 5.")
            years = [1, 2, 3, 5]
        args += ["--years", *[str(x) for x in years]]
    else:
        print("Modalidad no válida; se utilizarán varios horizontes.")
        args += ["--years", "1", "2", "3", "5"]

    capital = ask_float("Capital por activo (USD)", 85.0)
    fee = ask_float("Comisión por operación (EUR)", 1.0, 0.0, allow_zero=True)
    fx = ask_optional_float("Tipo de cambio USD por EUR (vacío = histórico automático)")
    output = ask_text("Carpeta de resultados", "results_backtest")

    args += [
        "--capital-usd", str(capital),
        "--fee-eur", str(fee),
        "--output", output,
    ]
    if fx is not None:
        args += ["--eurusd", str(fx)]

    print("\nResumen:")
    print(f"  Activos: {', '.join(tickers)}")
    print(f"  Capital por activo: {capital} USD")
    print(f"  Comisión por operación: {fee} EUR")
    print(f"  Resultados: {output}")
    if input("\n¿Iniciar el backtesting? (S/n): ").strip().lower() in ("n", "no"):
        print("Backtesting cancelado.")
        input("\nPulsa Enter para volver al menú...")
        return
    run_script("backtesting.py", args)


def show_menu() -> None:
    print("\n" + "=" * 64)
    print("                         QUANT LAB")
    print("              QUANTITATIVE RESEARCH PLATFORM")
    print("=" * 64)
    print("\n  FUNCIONES DISPONIBLES")
    print("  1. Análisis de mercado")
    print("  2. Backtesting histórico (Buy & Hold)")
    print("\n  PRÓXIMAS FUNCIONALIDADES")
    print("  3. Backtesting de estrategias técnicas       [EN DESARROLLO]")
    print("  4. Análisis fundamental                      [EN DESARROLLO]")
    print("  5. Optimización de carteras                  [EN DESARROLLO]")
    print("  6. Análisis cuantitativo completo            [FUTURO · DEEP RESEARCH]")
    print("\n  0. Salir")
    print("-" * 64)


def main() -> None:
    while True:
        show_menu()
        choice = input("Selecciona una opción: ").strip()

        if choice == "1":
            market_analysis()
        elif choice == "2":
            buy_and_hold_backtest()
        elif choice in ("3", "4", "5"):
            names = {
                "3": "Backtesting de estrategias técnicas",
                "4": "Análisis fundamental",
                "5": "Optimización de carteras",
            }
            print(f"\n{names[choice]} todavía está en desarrollo.")
            print("Esta opción se activará cuando implementemos y probemos sus módulos.")
            input("\nPulsa Enter para volver al menú...")
        elif choice == "6":
            print("\n" + "=" * 64)
            print("ANÁLISIS CUANTITATIVO COMPLETO · DEEP RESEARCH")
            print("=" * 64)
            print("Esta será la modalidad de investigación más exhaustiva de Quant Lab.")
            print("Combinará, cuando estén implementados y validados, estos bloques:")
            print("  • Datos históricos, calidad de datos y eventos corporativos")
            print("  • Análisis estadístico, riesgo y regímenes de mercado")
            print("  • Indicadores técnicos y análisis fundamental")
            print("  • Valoración financiera y escenarios")
            print("  • Monte Carlo intensivo y análisis de sensibilidad")
            print("  • Backtesting de múltiples estrategias y validación walk-forward")
            print("  • Optimización de carteras, restricciones y costes")
            print("  • Pruebas de robustez, stress testing y análisis fuera de muestra")
            print("  • Informe detallado, tablas, gráficos y trazabilidad del experimento")
            print("\nNo se ejecuta todavía: los módulos aún no están implementados.")
            print("La prioridad será la calidad metodológica, no solo aumentar el")
            print("número de simulaciones o el consumo de CPU/RAM.")
            input("\nPulsa Enter para volver al menú...")
        elif choice == "0":
            print("\nCerrando Quant Lab. ¡Hasta pronto!")
            break
        else:
            print("\nOpción no válida. Selecciona una opción del menú.")
            input("Pulsa Enter para continuar...")


if __name__ == "__main__":
    main()
