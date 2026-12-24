"""Interfaz interactiva para los motores cuantitativos."""
import json
import tempfile
from pathlib import Path

from quantitative_config import MODULES, default_config, load_config, merge_config, save_config


def configure(only=None):
    from menu import ask_float, ask_history_arguments, ask_int, ask_tickers, confirm_run, run_script

    print("\nANÁLISIS CUANTITATIVO · CONFIGURACIÓN")
    saved = input("Archivo JSON existente [Enter para configurar]: ").strip()
    try:
        config = load_config(Path(saved).expanduser()) if saved else merge_config({})
        if saved and config["level"] == "research":
            edit = input("¿Editar la configuración con el asistente de investigación? (s/N): ").strip().lower()
            if edit in ("s", "si", "sí"):
                from research_wizard import research_setup
                config = research_setup(config, only=only)
        if not saved:
            print("Nivel 1) Básico  2) Avanzado  3) Investigación")
            level = input("Nivel [1]: ").strip() or "1"
            config = default_config({"1": "basic", "2": "advanced", "3": "research"}.get(level, "basic"))
            if config["level"] == "research":
                from research_wizard import research_setup
                config = research_setup(config, only=only)
            else:
                config["data"]["tickers"] = ask_tickers()
                if only != "fundamental":
                    source = input("Fuente 1) Yahoo  2) CSV local [1]: ").strip() or "1"
                    if source == "2":
                        config["data"]["source"] = "csv"
                        config["data"]["path"] = input("Ruta del CSV o directorio OHLCV: ").strip()
                    history = ask_history_arguments()
                    if history[0] == "--period":
                        config["data"]["period"] = history[1]
                    else:
                        config["data"]["start"] = history[1]
                        config["data"]["end"] = history[3] if len(history) > 2 else None
                if only:
                    config["modules"] = [only]
                else:
                    print("Módulos disponibles:", ", ".join(MODULES))
                    raw = input("Módulos separados por espacios [" + " ".join(config["modules"]) + "]: ").strip()
                    if raw:
                        config["modules"] = raw.split()
                if config["level"] == "basic":
                    for module in config["modules"]:
                        if module == "monte_carlo":
                            config[module]["simulations"] = ask_int("Simulaciones Monte Carlo", 10000, 1)
                            config[module]["seed"] = ask_int("Semilla", 42, 0)
                        elif module == "backtest":
                            config[module]["capital"] = ask_float("Capital inicial por activo", 10000.0)
                            config[module]["strategies"] = ["buy_hold", "sma", "rsi", "macd",
                                                            "momentum", "mean_reversion", "breakout", "combined"]
                            config["advanced"]["train"] = ask_int("Sesiones de entrenamiento del laboratorio", 504, 20)
                            config["advanced"]["test"] = ask_int("Sesiones de prueba por tramo", 63, 2)
                        elif module == "portfolio":
                            objective = input("Objetivo 1) Máximo Sharpe  2) Mínima volatilidad [1]: ").strip()
                            config[module]["objective"] = "min_vol" if objective == "2" else "max_sharpe"
                        elif module == "fundamental":
                            source = input("Fundamentales 1) Automático  2) Manual  3) Yahoo [1]: ").strip()
                            config[module]["source"] = {"2": "manual", "3": "yahoo"}.get(source, "auto")
                            path = input("Archivo JSON con fichas fundamentales [Enter para omitir]: ").strip()
                            if path:
                                config[module]["assets"] = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
                else:
                    print("Introduce cambios como objeto JSON por módulo o pulsa Enter para conservarlo.")
                    for module in config["modules"]:
                        if module not in MODULES:
                            raise ValueError(f"Módulo desconocido: {module}")
                        print(f"{module}: {json.dumps(config[module], ensure_ascii=False)}")
                        raw = input("Cambios JSON [Enter]: ").strip()
                        if raw:
                            config = merge_config({**config, module: {
                                **config[module], **json.loads(raw)}})
        if only:
            config["modules"] = [only]
            config["profile"] = None
        config = merge_config(config)
        destination = input("Guardar configuración en JSON [Enter para omitir]: ").strip()
        if destination:
            save_config(config, Path(destination).expanduser())
        print("Módulos seleccionados:", ", ".join(config["modules"]))
        if confirm_run():
            with tempfile.TemporaryDirectory(prefix="quant-lab-") as directory:
                path = Path(directory) / "config.json"
                save_config(config, path)
                run_script("complete_analysis.py", ["--config", str(path)])
    except (ValueError, TypeError, OSError) as exc:
        print(f"Error de configuración: {exc}")
        input("Pulsa Enter para volver al menú...")
