"""Entrada simplificada para el análisis completo."""
import tempfile
from pathlib import Path

from depth_profiles import PROFILES, profile_config
from quantitative_config import DEPTHS, MODULES, save_config


def full_analysis():
    from menu import ask_float, ask_int, ask_period, ask_tickers, confirm_run, run_script

    print("\nANÁLISIS COMPLETO")
    tickers = ask_tickers()
    period = ask_period("5y")
    while True:
        seed = ask_int("Semilla común", 42, 0)
        if seed <= 4294967295:
            break
        print("La semilla máxima es 4294967295.")
    print("\nProfundidad del análisis")
    for i, key in enumerate(DEPTHS, 1):
        p = PROFILES[key]
        duration = f"objetivo {p['minutes']:g} min" if p["minutes"] else "sin tiempo objetivo"
        print(f"  {i}) {p['label']} · {duration}")
    while True:
        raw = input("Nivel [1]: ").strip() or "1"
        if raw.isdigit() and 1 <= int(raw) <= len(DEPTHS):
            profile = DEPTHS[int(raw) - 1]
            break
        print("Elige un número del 1 al 6.")
    base = {"data": {"tickers": tickers, "period": period}}
    config = profile_config(profile, seed, base=None)
    config["data"].update(base["data"])
    config["portfolio"]["capital"] = ask_float("Capital total para la cartera", 10000.0, 0.01)
    print(f"\nPerfil {PROFILES[profile]['label']} · Semilla {seed} · {len(MODULES)} módulos")
    if PROFILES[profile]["minutes"]:
        print("El tiempo es orientativo. Los estudios se detienen al alcanzar el presupuesto entre experimentos.")
    if len(tickers) < 2:
        print("Con un solo activo, la optimización de cartera y el factor de mercado requieren una referencia adicional.")
    if confirm_run():
        with tempfile.TemporaryDirectory(prefix="quant-lab-") as directory:
            path = Path(directory) / "config.json"
            save_config(config, path)
            run_script("complete_analysis.py", ["--config", str(path)])


def individual_analysis():
    from complete_menu import configure
    from research_wizard import MODULE_HELP

    print("\nANÁLISIS INDIVIDUAL")
    for i, module in enumerate(MODULES, 1):
        print(f"  {i}) {module} · {MODULE_HELP[module]}")
    print("  0) Volver")
    while True:
        raw = input("Módulo: ").strip()
        if raw == "0":
            return
        if raw.isdigit() and 1 <= int(raw) <= len(MODULES):
            configure(MODULES[int(raw) - 1])
            return
        print("Selecciona un módulo válido.")
