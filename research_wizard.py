"""Asistente interactivo en español para configurar investigación parámetro a parámetro."""
from __future__ import annotations

import copy
import json
from datetime import date
from pathlib import Path

from quantitative_config import MODULES, PERIODS, merge_config

MODULE_HELP = {
    "historical": "Estadísticas de rentabilidad y riesgo histórico.",
    "technical": "Indicadores técnicos y regímenes de mercado.",
    "fundamental": "Ratios financieros y valoración DCF.",
    "backtest": "Simula estrategias y sus costes.",
    "monte_carlo": "Simula escenarios y pérdidas posibles.",
    "portfolio": "Calcula asignaciones y la frontera eficiente.",
    "advanced": "Evalúa cruces SMA con walk-forward.",
    "factor": "Estima la sensibilidad a factores de mercado.",
    "regression": "Ajusta regresiones sobre retornos anteriores.",
    "garch": "Estima y proyecta la volatilidad con GARCH.",
    "machine_learning": "Entrena modelos con validación temporal.",
    "volatility_forecast": "Compara predicciones de volatilidad fuera de muestra.",
    "validation": "Estudia el sobreajuste de estrategias con CSCV.",
}

HELP = {
    "data": {
        "source": "Origen de precios. Yahoo descarga datos; CSV usa archivos locales.",
        "tickers": "Símbolos de los activos, separados por espacios.",
        "period": "Histórico a descargar si no indicas fecha inicial. mo son meses e y son años.",
        "start": "Primera fecha incluida, en formato AAAA-MM-DD. Vacío mantiene el periodo.",
        "end": "Última fecha incluida. Sin fecha final se usa la última sesión disponible.",
        "path": "Ruta al CSV de precios o al directorio con un CSV por activo.",
    },
    "historical": {
        "trading_days": "Sesiones por año para anualizar las métricas.",
        "risk_free_rate": "Tasa anual libre de riesgo. 0.03 significa 3 %.",
        "weights": "Pesos iniciales de la cartera en el orden de los activos. Deben sumar 1. Vacío usa pesos iguales.",
    },
    "technical": {
        "sma": "Ventanas en sesiones de las medias simples.",
        "ema": "Ventanas en sesiones de las medias exponenciales.",
        "rsi_period": "Sesiones utilizadas para calcular el RSI.",
        "rsi_low": "Nivel de sobreventa del RSI, entre 0 y 100.",
        "rsi_high": "Nivel de sobrecompra del RSI, entre 0 y 100.",
        "macd_fast": "Ventana rápida de la EMA del MACD.",
        "macd_slow": "Ventana lenta de la EMA del MACD.",
        "macd_signal": "Ventana de suavizado de la señal MACD.",
        "bollinger_period": "Sesiones de la media y desviación de Bollinger.",
        "bollinger_std": "Número de desviaciones a cada lado de la media.",
        "atr_period": "Sesiones para suavizar el rango verdadero medio.",
        "regime_window": "Ventana de media móvil para clasificar la tendencia.",
        "regime_vol_window": "Sesiones para estimar la volatilidad del régimen.",
        "regime_vol_threshold": "Volatilidad anual que indica alta volatilidad. 0.25 significa 25 %.",
        "volume_window": "Sesiones para la media del volumen.",
    },
    "fundamental": {
        "source": "Auto elige según los datos. Manual usa tus fichas. Yahoo consulta estados actuales.",
        "growth": "Crecimiento anual previsto del flujo libre. 0.05 significa 5 %.",
        "wacc": "Coste medio ponderado del capital. 0.10 significa 10 %.",
        "terminal_growth": "Crecimiento perpetuo tras el horizonte. Debe ser menor que WACC.",
        "horizon": "Años de proyección explícita del DCF.",
        "terminal_margin": "Margen de flujo libre sobre ventas en el año terminal. Vacío prolonga el flujo proyectado.",
    },
    "backtest": {
        "strategies": "Estrategias que quieres probar. Puedes elegir varias.",
        "capital": "Dinero inicial por activo, en la moneda de sus precios.",
        "fee": "Comisión fija por cada compra o venta, en la moneda del precio.",
        "slippage_bps": "Coste de ejecución en puntos básicos. 10 puntos equivalen a 0.1 %.",
        "fast": "Ventana de la media rápida para la estrategia SMA.",
        "slow": "Ventana de la media lenta para la estrategia SMA.",
        "exposure": "Fracción del capital usada al abrir una posición. 1 significa 100 %.",
        "stop_loss": "Pérdida desde la entrada que activa una salida. 0.1 significa 10 %. Vacío lo desactiva.",
        "take_profit": "Ganancia desde la entrada que activa una salida. Vacío la desactiva.",
        "rsi_period": "Sesiones del RSI usado por la estrategia.",
        "rsi_low": "Nivel de entrada por sobreventa del RSI.",
        "rsi_high": "Nivel de salida por sobrecompra del RSI.",
        "macd_fast": "Ventana rápida del MACD.",
        "macd_slow": "Ventana lenta del MACD.",
        "macd_signal": "Ventana de la señal MACD.",
        "momentum_window": "Sesiones para medir el momentum.",
        "mean_window": "Sesiones de la media para reversión.",
        "mean_std": "Distancia a la media, en desviaciones, para entrar en reversión.",
        "momentum_threshold": "Retorno mínimo para entrar por momentum. 0.02 significa 2 %.",
        "breakout_window": "Sesiones anteriores para calcular los límites de ruptura.",
        "combined_strategies": "Señales que forman la estrategia combinada.",
        "combined_mode": "All exige todas las señales activas. Any acepta una sola.",
    },
    "monte_carlo": {
        "models": "GBM usa retornos normales, bootstrap remuestrea el histórico y Student t incorpora colas pesadas.",
        "simulations": "Número de escenarios simulados por modelo y horizonte. Más escenarios requieren más tiempo.",
        "horizons": "Horizontes en sesiones. 21 equivale aproximadamente a un mes bursátil.",
        "seed": "Semilla para repetir los mismos escenarios.",
        "chunk_size": "Escenarios procesados por bloque para limitar el uso de memoria.",
        "confidence": "Nivel para percentiles y VaR/CVaR. 0.95 significa 95 %.",
        "block_size": "Sesiones consecutivas por bloque de bootstrap. 1 remuestrea días aislados.",
        "student_df": "Grados de libertad de Student t. Valores bajos producen colas más pesadas. Debe superar 2.",
        "weights": "Pesos iniciales de cartera en el orden de los activos. Vacío usa pesos iguales.",
        "histogram_bins": "Número de barras del histograma de resultados.",
    },
    "portfolio": {
        "capital": "Dinero disponible para invertir. Los importes se expresan en la misma moneda elegida por ti.",
        "objective": "Max_sharpe busca mayor retorno ajustado por riesgo. Min_vol busca menor volatilidad.",
        "min_weight": "Peso mínimo de cada activo. 0.1 significa 10 %.",
        "max_weight": "Peso máximo de cada activo. 0.5 significa 50 %.",
        "frontier_points": "Cantidad de carteras objetivo para dibujar la frontera.",
        "risk_free_rate": "Tasa anual libre de riesgo para calcular Sharpe.",
    },
    "advanced": {
        "model": "Walk_forward elige ventanas SMA con datos pasados y prueba el tramo siguiente.",
        "train": "Sesiones de entrenamiento de cada tramo.",
        "test": "Sesiones fuera de muestra por tramo.",
        "fast_windows": "Ventanas rápidas SMA que se compararán.",
        "slow_windows": "Ventanas lentas SMA que se compararán.",
    },
    "factor": {
        "source": "Market usa un activo como factor. CSV permite varios factores diarios.",
        "path": "Ruta del CSV con Date y los retornos factoriales diarios.",
        "market_ticker": "Ticker de referencia del mercado. Vacío usa el primer activo.",
        "columns": "Nombres de las columnas de factores del CSV. Market utiliza MKT.",
        "risk_free_column": "Columna del CSV con la tasa diaria libre de riesgo. Vacío usa la tasa anual.",
        "risk_free_rate": "Tasa anual libre de riesgo si no se proporciona una columna diaria.",
        "test_fraction": "Fracción final reservada para evaluar el ajuste. 0.2 significa 20 %.",
        "hac_lags": "Retardos para corregir los errores estándar por autocorrelación.",
    },
    "regression": {
        "lags": "Número de retornos anteriores usados como predictores.",
        "market_ticker": "Activo de referencia opcional para añadir sus retornos anteriores.",
        "test_fraction": "Fracción final de datos reservada para prueba.",
        "hac_lags": "Retardos para los errores estándar HAC.",
    },
    "garch": {
        "variant": "Garch incluye GJR si o es mayor que cero. Egarch modela la log-varianza.",
        "p": "Número de retardos de shocks en el modelo.",
        "q": "Número de retardos de varianza.",
        "o": "Número de términos asimétricos. 0 desactiva la asimetría.",
        "distribution": "Normal usa colas normales. T y skewt permiten colas pesadas y asimetría.",
        "mean": "Constant estima la media. Zero supone media cero.",
        "horizon": "Sesiones futuras de volatilidad que se proyectarán.",
        "max_iterations": "Máximo de iteraciones del ajuste numérico.",
        "simulation_paths": "Trayectorias para el pronóstico multipaso de EGARCH.",
        "seed": "Semilla de las simulaciones EGARCH.",
        "tolerance": "Precisión solicitada al optimizador del modelo.",
        "hold_back": "Observaciones iniciales excluidas del ajuste. Vacío elige el valor automático.",
    },
    "machine_learning": {
        "model": "Ridge es lineal. Random forest y boosting combinan árboles.",
        "target": "Return predice retorno acumulado. Volatility predice volatilidad anualizada.",
        "horizon": "Sesiones futuras que abarca cada predicción.",
        "lags": "Retornos anteriores usados para construir las variables de entrada.",
        "train": "Observaciones supervisadas utilizadas para entrenar cada tramo.",
        "test": "Observaciones predichas antes de volver a entrenar.",
        "validation_fraction": "Parte final del entrenamiento para elegir el parámetro. 0.2 significa 20 %.",
        "search_values": "Valores a comparar. Ridge usa alpha, bosque profundidad y boosting número de hojas.",
        "trees": "Número de árboles o iteraciones de boosting.",
        "seed": "Semilla para repetir el entrenamiento.",
        "min_samples_leaf": "Mínimo de observaciones por hoja de un árbol.",
        "learning_rate": "Tamaño de cada paso del modelo boosting.",
        "max_features": "Fracción de variables disponibles en cada división del bosque.",
        "l2_regularization": "Penalización L2 de las hojas de boosting.",
    },
    "volatility_forecast": {
        "model": "Garch estima un modelo condicional. Ewma da más peso a lo reciente. Historical usa el promedio.",
        "train": "Sesiones anteriores disponibles para cada pronóstico.",
        "test": "Sesiones finales reservadas para evaluar pronósticos.",
        "refit": "Frecuencia de reestimación de GARCH en sesiones.",
        "ewma_lambda": "Persistencia de EWMA. Cerca de 1 da más peso al pasado.",
    },
    "validation": {
        "blocks": "Número par de bloques temporales para CSCV.",
        "max_splits": "Máximo de particiones CSCV evaluadas.",
        "seed": "Semilla para seleccionar particiones cuando hay muchas.",
        "fast_windows": "Ventanas rápidas SMA que se compararán.",
        "slow_windows": "Ventanas lentas SMA que se compararán.",
    },
}

WINDOW_HELP = {
    "start": "Primera fecha incluida solo para este módulo.",
    "end": "Última fecha incluida solo para este módulo.",
    "lookback": "Máximo de sesiones finales para este módulo. Vacío usa todo el intervalo.",
}
ASSET_HELP = {
    "price": "Precio por acción", "eps": "Beneficio por acción", "eps_growth": "Crecimiento del beneficio por acción",
    "book_value_per_share": "Valor contable por acción", "enterprise_value": "Valor de empresa",
    "ebitda": "Beneficio antes de intereses, impuestos y amortizaciones", "net_income": "Beneficio neto",
    "equity": "Patrimonio", "invested_capital": "Capital invertido", "nopat": "Beneficio operativo después de impuestos",
    "revenue": "Ingresos", "previous_revenue": "Ingresos del periodo anterior", "gross_profit": "Beneficio bruto",
    "operating_income": "Beneficio operativo", "debt": "Deuda total", "cash": "Caja",
    "current_assets": "Activo corriente", "current_liabilities": "Pasivo corriente",
    "free_cash_flow": "Flujo libre para la empresa (FCFF)", "dividend_per_share": "Dividendo por acción",
    "shares": "Número de acciones", "net_debt": "Deuda neta", "reported_free_cash_flow": "Flujo libre reportado",
}

ENUMS = {
    ("data", "source"): ("yahoo", "csv"),
    ("data", "period"): PERIODS,
    ("fundamental", "source"): ("auto", "manual", "yahoo"),
    ("backtest", "combined_mode"): ("all", "any"),
    ("portfolio", "objective"): ("max_sharpe", "min_vol"),
    ("advanced", "model"): ("walk_forward",),
    ("factor", "source"): ("market", "csv"),
    ("garch", "variant"): ("garch", "egarch"),
    ("garch", "distribution"): ("normal", "t", "skewt"),
    ("garch", "mean"): ("constant", "zero"),
    ("machine_learning", "model"): ("ridge", "random_forest", "hist_gradient_boosting"),
    ("machine_learning", "target"): ("return", "volatility"),
    ("volatility_forecast", "model"): ("garch", "ewma", "historical"),
}
LIST_ENUMS = {
    ("backtest", "strategies"): ("buy_hold", "sma", "rsi", "macd", "momentum", "mean_reversion", "breakout", "combined"),
    ("backtest", "combined_strategies"): ("buy_hold", "sma", "rsi", "macd", "momentum", "mean_reversion", "breakout"),
    ("monte_carlo", "models"): ("gbm", "bootstrap", "student_t"),
}
OPTION_HELP = {
    "yahoo": "Descargar datos de Yahoo", "csv": "Leer archivos locales",
    "auto": "Elegir fuente automáticamente", "manual": "Usar fichas proporcionadas",
    "all": "Exigir todas las señales", "any": "Aceptar cualquier señal",
    "max_sharpe": "Maximizar retorno ajustado por volatilidad", "min_vol": "Minimizar volatilidad",
    "walk_forward": "Entrenar con el pasado y evaluar el tramo siguiente",
    "market": "Usar un activo como referencia", "garch": "Volatilidad condicional GARCH",
    "egarch": "Volatilidad condicional en escala logarítmica",
    "normal": "Distribución normal", "t": "Student t, con colas pesadas",
    "skewt": "Student t asimétrica", "constant": "Estimar una media constante", "zero": "Suponer media cero",
    "ridge": "Regresión lineal regularizada", "random_forest": "Bosque de árboles",
    "hist_gradient_boosting": "Árboles de boosting", "return": "Retorno acumulado",
    "volatility": "Volatilidad anualizada", "ewma": "Media exponencial de volatilidad",
    "historical": "Promedio histórico", "buy_hold": "Comprar y mantener",
    "sma": "Cruce de medias simples", "rsi": "Sobreventa y sobrecompra",
    "macd": "Cruce de MACD y señal", "momentum": "Seguimiento del retorno reciente",
    "mean_reversion": "Retorno hacia la media", "breakout": "Ruptura de máximos o mínimos",
    "combined": "Combinar señales", "gbm": "Movimiento browniano geométrico",
    "bootstrap": "Remuestreo del histórico", "student_t": "Retornos con colas pesadas",
}
NULL_TYPES = {
    "start": str, "end": str, "path": str, "market_ticker": str, "risk_free_column": str,
    "lookback": int, "hold_back": int, "stop_loss": float, "take_profit": float, "terminal_margin": float,
}


def display(value):
    return "ninguno" if value is None else json.dumps(value, ensure_ascii=False)


def parse_value(raw, current, key, section, asset=False):
    """Convierte una respuesta sin cambiar el tipo esperado por la configuración."""
    raw = raw.strip()
    if not raw:
        return copy.deepcopy(current)
    if raw.lower() in ("/none", "ninguno", "null"):
        if key in NULL_TYPES or asset:
            return None
        raise ValueError("Este parámetro no admite un valor vacío.")
    if (section, key) in ENUMS:
        return raw.lower()
    if isinstance(current, list):
        if raw.startswith("["):
            values = json.loads(raw)
            if not isinstance(values, list):
                raise ValueError("Introduce una lista.")
        else:
            values = raw.replace(",", " ").split()
        if key == "weights" and not values:
            return []
        numeric = key in ("sma", "ema", "horizons", "fast_windows", "slow_windows", "weights", "search_values")
        if numeric:
            if key == "search_values":
                return [int(v) if str(v).lstrip("-").isdigit() else float(v) for v in values]
            kind = float if key == "weights" else int
            return [kind(v) for v in values]
        if section == "data" and key == "tickers":
            return [str(v).upper() for v in values]
        return [str(v) for v in values]
    kind = NULL_TYPES.get(key, type(current) if current is not None else float)
    if asset:
        kind = float
    if key in ("rsi_low", "rsi_high"):
        kind = float
    if key == "market_ticker":
        return raw.upper()
    if key in ("start", "end"):
        try:
            date.fromisoformat(raw)
        except ValueError:
            raise ValueError("Usa una fecha AAAA-MM-DD.") from None
    if kind in (float, int):
        return kind(raw.replace(",", "."))
    return raw


def ask_field(section, key, current, explanation, asset=False):
    options = ENUMS.get((section, key)) or LIST_ENUMS.get((section, key))
    print(f"\n{key} · {explanation}")
    if options:
        print("Opciones")
        for i, value in enumerate(options, 1):
            print(f"  {i}) {value} · {OPTION_HELP.get(value, value)}")
    if isinstance(current, list):
        print("Escribe valores separados por espacios y usa punto decimal en listas. Para listas vacías usa [].")
    print("Enter conserva el valor. /none borra un valor opcional. /default conserva el resto del bloque.")
    while True:
        raw = input(f"Valor [{display(current)}]: ").strip()
        if raw == "/default":
            return current, True
        try:
            if options and raw:
                if (section, key) in ENUMS and raw.isdigit() and 1 <= int(raw) <= len(options):
                    raw = options[int(raw) - 1]
                elif (section, key) in LIST_ENUMS and not raw.startswith("["):
                    raw = " ".join(options[int(v) - 1] if v.isdigit() and 1 <= int(v) <= len(options)
                                   else v for v in raw.replace(",", " ").split())
            value = parse_value(raw, current, key, section, asset)
            if value is not None and options:
                values = value if isinstance(value, list) else [value]
                if not values or any(v not in options for v in values):
                    raise ValueError("Elige una de las opciones indicadas.")
            return value, False
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            print(f"Valor no válido. {exc}")


def ask_assets(assets, tickers):
    print("\nLas fichas permiten calcular ratios y DCF. Los campos ausentes se dejan sin calcular.")
    print("1) Editar por activo  2) Cargar JSON  3) Conservar fichas")
    choice = input("Opción [3]: ").strip() or "3"
    if choice == "2":
        path = input("Ruta del JSON con fichas por ticker: ").strip()
        return json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if choice != "1":
        return assets
    result = copy.deepcopy(assets)
    for ticker in tickers:
        print(f"\nFicha de {ticker}. Los importes deben usar una moneda y escala coherentes.")
        ficha = result.setdefault(ticker, {})
        for key, explanation in ASSET_HELP.items():
            value, skip = ask_field("fundamental", key, ficha.get(key), explanation, asset=True)
            if value is None:
                ficha.pop(key, None)
            else:
                ficha[key] = value
            if skip:
                break
    return result


def repair_section(config, section, previous):
    """Permite corregir un campo concreto o recuperar el bloque anterior."""
    block = config[section]
    while True:
        try:
            merge_config({"data": config["data"], section: block})
            return
        except (ValueError, TypeError) as exc:
            print(f"Hay parámetros incompatibles. {exc}")
        fields = []
        for key, value in block.items():
            if key == "window" or (section == "fundamental" and key == "dcf"):
                fields.extend((key, subkey) for subkey in value)
            else:
                fields.append((key,))
        print("Elige el parámetro que quieres corregir.")
        for i, path in enumerate(fields, 1):
            print(f"  {i}) {'.'.join(path)}")
        try:
            merge_config({"data": previous if section == "data" else config["data"], section: previous})
            can_restore = True
        except (ValueError, TypeError):
            can_restore = False
        if can_restore:
            print("  0) Recuperar el bloque anterior")
        raw = input("Número: ").strip()
        if raw == "0" and can_restore:
            config[section] = previous
            return
        if not raw.isdigit() or not 1 <= int(raw) <= len(fields):
            print("Elige un número de la lista.")
            continue
        path = fields[int(raw) - 1]
        if path == ("assets",):
            block["assets"] = ask_assets(block["assets"], config["data"]["tickers"])
            continue
        parent = block if len(path) == 1 else block[path[0]]
        key = path[-1]
        help_text = (WINDOW_HELP[key] if path[0] == "window" else HELP[section][key])
        parent[key], _ = ask_field(section, key, parent[key], help_text)


def edit_section(config, section, only=None):
    """Edita un bloque y valida sus dependencias al terminar."""
    if section == "data" and isinstance(config["data"]["period"], str):
        config["data"]["period"] = config["data"]["period"].strip().lower()
    previous = copy.deepcopy(config[section])
    while True:
        print(f"\n{'=' * 52}\n{section.upper()} · {MODULE_HELP.get(section, 'Datos de entrada.')}")
        block = config[section]
        keys = list(block)
        if section == "data" and only == "fundamental":
            keys = ["tickers"]
        skip = False
        for key in keys:
            if key == "window":
                print("\nVentana temporal propia del módulo.")
                for field, explanation in WINDOW_HELP.items():
                    value, skip = ask_field(section, field, block["window"][field], explanation)
                    block["window"][field] = value
                    if skip:
                        break
                if skip:
                    break
            elif section == "fundamental" and key == "assets":
                block[key] = ask_assets(block[key], config["data"]["tickers"])
            elif section == "fundamental" and key == "dcf":
                for field, current in block["dcf"].items():
                    value, skip = ask_field(section, field, current, HELP[section][field])
                    block["dcf"][field] = value
                    if skip:
                        break
                if skip:
                    break
            else:
                if section == "data":
                    if key == "path" and block["source"] != "csv":
                        continue
                    if key == "period" and block["start"]:
                        continue
                if section == "factor" and key == "path" and block["source"] != "csv":
                    continue
                # Al cambiar de familia de modelo se ofrecen valores válidos para su búsqueda.
                old_model = block.get("model")
                value, skip = ask_field(section, key, block[key], HELP[section][key])
                block[key] = value
                if section == "machine_learning" and key == "model" and value != old_model:
                    block["search_values"] = [2, 4, 8] if value != "ridge" else [0.1, 1.0, 10.0]
                if skip:
                    break
        try:
            partial = {"data": config["data"], section: block}
            merge_config(partial)
            return
        except (ValueError, TypeError) as exc:
            repair_section(config, section, previous)
            return


def choose_modules(current):
    print("\nElige los módulos que quieres ejecutar.")
    for i, module in enumerate(MODULES, 1):
        print(f"{i:2}) {module} · {MODULE_HELP[module]}")
    while True:
        raw = input("Números o nombres separados por espacios [Enter conserva selección]: ").strip()
        if not raw:
            return current
        if raw.lower() in ("todos", "all"):
            return list(MODULES)
        try:
            result = [MODULES[int(v) - 1] if v.isdigit() and 1 <= int(v) <= len(MODULES) else v
                      for v in raw.replace(",", " ").split()]
            if result and len(set(result)) == len(result) and all(v in MODULES for v in result):
                return result
        except (ValueError, IndexError):
            pass
        print("Selecciona módulos válidos sin repetir.")


def research_setup(config, only=None, choose=True):
    """Configura datos y bloques seleccionados, conservando el resto."""
    print("\nASISTENTE DE INVESTIGACIÓN")
    print("Cada pregunta explica su efecto. Enter conserva el valor mostrado.")
    old_tickers = list(config["data"]["tickers"])
    edit_section(config, "data", only)
    if old_tickers != config["data"]["tickers"]:
        for section in ("historical", "monte_carlo"):
            weights = config[section]["weights"]
            if weights:
                print(f"Los activos han cambiado. Revisa los pesos de {section}.")
                while True:
                    value, _ = ask_field(section, "weights", weights, HELP[section]["weights"])
                    if not value or (len(value) == len(config["data"]["tickers"]) and
                                     all(0 <= w <= 1 for w in value) and abs(sum(value) - 1) < 1e-8):
                        config[section]["weights"] = value
                        break
                    print("Introduce un peso por activo que sume 1, o [] para pesos iguales.")
        for section in ("factor", "regression"):
            ticker = config[section]["market_ticker"]
            if ticker and ticker not in config["data"]["tickers"]:
                print(f"{section} usará la referencia automática al desaparecer {ticker}.")
                config[section]["market_ticker"] = None
    if only:
        config["modules"] = [only]
    elif choose:
        config["modules"] = choose_modules(config["modules"])
    sections = list(config["modules"])
    for dependency in ("backtest", "garch"):
        needed = (dependency == "backtest" and any(m in sections for m in ("advanced", "validation"))) or (
            dependency == "garch" and "volatility_forecast" in sections)
        if needed and dependency not in sections:
            sections.append(dependency)
            print(f"{dependency} también configura los cálculos compartidos.")
    for section in sections:
        print(f"\n{section} · {MODULE_HELP[section]}")
        answer = input("¿Configurar sus parámetros uno a uno? (S/n): ").strip().lower()
        if answer not in ("n", "no"):
            edit_section(config, section)
    return merge_config(config)
