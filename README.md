# Quant Lab

Laboratorio personal de análisis cuantitativo de acciones con Python. El objetivo es aprender estadística, análisis de riesgo, simulación, backtesting y buenas prácticas de ingeniería de software. Es un proyecto educativo: sus resultados no son recomendaciones de inversión.

## Funcionalidades actuales

| Módulo | Qué hace | Estado |
|---|---|---|
| `main.py` | Punto de entrada principal: inicia el menú interactivo | Disponible |
| `market_analysis.py` | Análisis histórico multiactivo, riesgo, indicadores y simulaciones Monte Carlo | Disponible |
| `backtesting.py` | Backtesting histórico de compra y mantenimiento (*buy-and-hold*) | Disponible |
| `strategy_backtesting.py` | Estrategia de cruce de medias móviles SMA frente a Buy & Hold | Disponible |
| `menu.py` | Menú interactivo para ejecutar los módulos sin memorizar comandos | Disponible |
| `indicators.py` | Cálculo reutilizable de indicadores técnicos | Disponible |
| `complete_analysis.py` | Coordinación modular del análisis cuantitativo completo | Disponible |
| `quantitative_engines.py` | Motores históricos, técnicos, fundamentales, estrategias, simulación y cartera | Disponible |
| `quantitative_config.py` | Configuración versionada y validación | Disponible |
| `advanced_models.py` | Factores, regresión, GARCH, aprendizaje automático y validación temporal | Disponible |
| `fundamental_data.py` | Extracción fundamental opcional de Yahoo y trazabilidad | Disponible |

También incluye pruebas unitarias para los indicadores y el motor de backtesting de estrategias.

## Requisitos e instalación

- Python 3.10 o posterior.
- Conexión a Internet para descargar datos de Yahoo Finance.
- Git, si se desea clonar el repositorio.

### Preparar o reparar el entorno

Desde la carpeta del proyecto ejecuta

```bash
python3 setup_env.py
.venv/bin/python main.py
```

El instalador crea el entorno local e instala las dependencias. Si detecta un entorno incompleto o trasladado desde otra carpeta, conserva el anterior con el nombre `.venv.backup-...`. No necesitas activar el entorno para iniciar Quant Lab.

En Windows utiliza `python setup_env.py` y `.venv\Scripts\python.exe main.py`.

Clona el repositorio y crea un entorno virtual propio:

```bash
git clone <URL_DEL_REPOSITORIO>
cd <CARPETA_DEL_PROYECTO>
python -m venv .venv
```

Activa el entorno virtual.

**Linux y macOS:**

```bash
source .venv/bin/activate
```

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

Instala las dependencias:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si PowerShell bloquea la activación del entorno virtual, se puede ejecutar Python directamente desde `.venv\Scripts\python.exe` sin activar el entorno.

## Estructura del proyecto

```text
.
├── main.py                       # Punto de entrada principal: abre el menú
├── menu.py                       # Lógica del menú interactivo
├── market_analysis.py            # Análisis histórico, riesgo, indicadores y Monte Carlo
├── indicators.py                 # Cálculos de RSI, MACD, SMA y volatilidad móvil
├── backtesting.py                # Backtesting buy-and-hold
├── strategy_backtesting.py       # Backtesting SMA long/cash frente a buy-and-hold
├── test_indicators.py            # Pruebas unitarias de indicadores
├── test_strategy_backtesting.py  # Pruebas del motor de estrategias
├── requirements.txt              # Dependencias
├── README.md
├── results/                      # Salidas de market_analysis.py (no se versionan)
├── results_backtest/             # Salidas de backtesting.py (no se versionan)
└── results_strategy/             # Salidas de strategy_backtesting.py (no se versionan)
```

Los directorios de resultados se crean automáticamente al ejecutar cada módulo. El entorno `.venv/` también es local: no debe copiarse a GitHub ni compartirse entre sistemas operativos.

## Menú interactivo

La forma más sencilla de utilizar el proyecto:

```bash
python main.py
```

El menú principal ofrece tres opciones. Pulsar **Enter** conserva el valor predeterminado.

| Opción | Función |
|---|---|
| 1 | Análisis completo con profundidad y semilla común |
| 2 | Análisis individual de un módulo |
| 3 | Configuración avanzada y asistente de investigación |
| 0 | Salir |

Para automatización o uso avanzado también se pueden ejecutar directamente los módulos, como se explica en las secciones siguientes.

El lanzador utiliza el intérprete local del proyecto cuando está disponible.

## Análisis cuantitativo completo

La opción 1 ejecuta los 12 módulos y estudios adicionales. Solicita activos, periodo, semilla y profundidad.

| Nivel | Trabajo adicional | Tiempo objetivo |
|---|---|---|
| Simple | 8 estudios complementarios | Sin objetivo |
| Medianamente simple | 32 estudios y más ventanas | Sin objetivo |
| Detallado | Más escenarios y estudios de sensibilidad | 15 min |
| Alto | Más búsquedas temporales y simulaciones | 42,5 min |
| Muy alto | Mayor profundidad de modelos y simulación | 75 min |
| Ultra | Mayor número de escenarios y estudios | 150 min |

Los tiempos son objetivos orientativos de cálculo. El programa mide el tiempo transcurrido y detiene los estudios entre experimentos al alcanzar el presupuesto. La descarga queda fuera del presupuesto. Un experimento en curso puede superar el objetivo. La duración depende del histórico, los activos y el equipo. No se han medido estos tiempos en los dos equipos indicados.

Los estudios se guardan en `studies.jsonl`, `studies_summary.csv` y `studies_report.html` junto al informe base. Si se interrumpe una ejecución larga, se puede continuar con

```bash
python complete_analysis.py --resume-studies RUTA_RESULTADOS --budget-minutes 180
```

El presupuesto es acumulado e incluye el análisis base. Para ampliar también el límite de estudios se puede añadir `--max-trials`. La carpeta conserva la configuración y las copias de datos necesarias.

```bash
python complete_analysis.py --profile detallado --seed 42 --tickers AAPL MSFT
```

La opción 2 permite ejecutar un módulo. La opción 3 conserva el asistente de configuración detallada. La línea de comandos también está disponible.

```bash
python complete_analysis.py --help
python complete_analysis.py --init-config config.json
python complete_analysis.py --config config.json --modules historical technical
python complete_analysis.py --tickers AAPL ORCL --modules portfolio
python complete_analysis.py --tickers AAPL --modules backtest --period 3y
python complete_analysis.py --level research --save-config research.json
```

El nivel básico ofrece valores predeterminados y ajustes esenciales. El avanzado permite modificar los parámetros de cada módulo mediante objetos JSON o editar el archivo de configuración. Investigación añade por defecto Monte Carlo con 50.000 simulaciones, innovaciones Student t y los módulos cuantitativos avanzados. El nivel es un punto de partida configurable y los parámetros guardados conservan sus valores.

### Asistente de investigación

Ejecuta `python main.py`, elige la opción 3 y después el nivel Investigación. El asistente pregunta por los datos, permite seleccionar módulos por número y ofrece configurar cada bloque. Cada pregunta explica el parámetro y muestra su valor actual.

- Pulsa **Enter** para conservar el valor mostrado.
- Escribe **/default** para conservar el resto del bloque.
- Escribe **/none** para borrar un parámetro opcional, como un stop loss.
- Introduce varias ventanas o pesos separados por espacios, por ejemplo `10 20 50` o `0.6 0.4`.
- En las opciones enumeradas puedes escribir el número correspondiente.

Por ejemplo, al configurar GARCH puedes elegir GARCH o EGARCH y después responder a las preguntas sobre retardos, distribución y estimación. Los valores incompatibles se señalan al terminar el bloque para que puedas corregirlos.

Puedes guardar la configuración al final y volver a cargarla más adelante. Si el archivo es de investigación, el menú ofrece editarlo con el mismo asistente. La opción 2 permite configurar un único módulo.

### Probar sin conexión

El ejemplo utiliza activos y estados financieros ficticios.

```bash
python examples/generate_demo_data.py
python complete_analysis.py --config examples/complete_config.json
```

Cada ejecución crea una carpeta independiente en `results_complete/` con `report.html`, tablas CSV, gráficos, `config.json`, `status.json`, `data_quality.json`, `environment.json` y una copia de los precios utilizados en `data/`. `replay.json` utiliza las copias locales de precios, factores y fundamentales para repetir los cálculos sin volver a consultar Yahoo. Ejecútalo con `python complete_analysis.py --config RUTA/replay.json`. Si se mueve la carpeta, actualiza sus rutas absolutas. Las versiones utilizadas quedan registradas en `environment.json`.

### Informes HTML por activo y comparaciones

Abre `comparison.html` en la carpeta de resultados para navegar sin conexión.

Los informes individuales incluyen gráficos de medias, RSI, bandas de Bollinger y curvas de capital de las estrategias cuando se ejecutan esos módulos. Monte Carlo genera trayectorias ilustrativas por acción y modelo hasta el horizonte máximo configurado, junto con histogramas por horizonte. Las trayectorias usan una muestra reproducible con semilla independiente de las simulaciones de las métricas. Los gráficos también aparecen en el informe completo.

- `tickers/` contiene un informe por símbolo con los resultados de sus módulos, gráficos y enlaces a los CSV.
- `pairs/` contiene una comparación por cada pareja de símbolos, con precios normalizados, correlación, beta, error de seguimiento y resultados disponibles de estrategias, simulaciones y fundamentales.
- `comparison.html` reúne los informes, la matriz de correlaciones y las asignaciones de cartera disponibles. `comparison_metrics.csv` y `pair_metrics.csv` permiten reutilizar los datos.
- `report.html` conserva el informe completo de todos los módulos. Los estudios de profundidad añaden un resumen a cada informe individual y mantienen los resultados completos en sus archivos habituales.

Se recomienda comparar entre 4 y 5 acciones para facilitar la lectura. Se admiten más y se genera una página por cada pareja sin duplicar el orden. Con 5 activos se generan 10 parejas y con 10 se generan 45. Las estadísticas de cada pareja usan sus sesiones comunes sin rellenar precios ausentes. Los resúmenes individuales pueden cubrir fechas distintas.

### Propuesta de cartera

En el menú de análisis completo se solicita el capital total. También puedes configurar `portfolio.capital` en el JSON. Por defecto se usan 10 000 unidades monetarias y el objetivo `max_sharpe`. El objetivo `min_vol` prioriza la menor volatilidad estimada. Los límites `min_weight` y `max_weight` controlan la concentración.

La comparación general muestra el porcentaje y el importe propuestos por activo, las alternativas de mínima volatilidad y equiponderación, la frontera eficiente y las correlaciones. El ranking individual utiliza Sharpe histórico y la asignación considera además las correlaciones. Los importes se redondean a céntimos para sumar el capital indicado. Los resultados son estimaciones históricas, sin garantía de rentabilidad y sin costes, impuestos ni conversión de divisas.

### Módulos y parámetros

| Módulo | Contenido y ajustes |
|---|---|
| `historical` | Retorno acumulado y anualizado, volatilidad, Sharpe, asimetría, curtosis de exceso, drawdown, recuperación, distribución y correlación. Ajustes de anualización, tasa libre de riesgo y pesos de cartera. |
| `technical` | SMA, EMA, RSI, MACD, Bollinger, ATR, volumen y régimen según tendencia y volatilidad. Ventanas, umbrales y multiplicadores configurables. |
| `fundamental` | PER, PEG, P/B, EV/EBITDA, ROE, ROIC, márgenes, crecimiento, deuda, liquidez, dividendos, flujo libre y DCF. Fuente manual o Yahoo, con fichas manuales prioritarias. |
| `backtest` | Buy & Hold, SMA, RSI, MACD, momentum, reversión a la media, ruptura y combinación SMA/MACD. Capital, exposición inicial, stop loss, toma de beneficios, comisión fija, deslizamiento en puntos básicos y ventanas configurables. |
| `monte_carlo` | GBM, bootstrap circular por bloques y retornos logarítmicos Student t. Simulación conjunta de activos y cartera, horizontes en sesiones, semilla, confianza, bloques y pesos. |
| `portfolio` | Markowitz con mínima volatilidad o máximo Sharpe, frontera eficiente, pesos, correlaciones y comparación equiponderada. Límites de pesos, objetivo y tasa libre de riesgo configurables. |
| `advanced` | Walk-forward de ventanas SMA. Selecciona por Sharpe en entrenamiento y evalúa cada tramo posterior fuera de muestra. Permite configurar ventanas de entrenamiento, prueba y búsqueda. |
| `factor` | Regresión multifactorial con intercepto, errores HAC y evaluación cronológica. Usa un índice de mercado o factores diarios externos. |
| `regression` | OLS con retardos propios y, opcionalmente, de un activo de referencia. Incluye coeficientes HAC y errores fuera de muestra. |
| `garch` | GARCH, GJR-GARCH y EGARCH con órdenes y distribución configurables. Estimación, parámetros y pronóstico de volatilidad. |
| `machine_learning` | Ridge, Random Forest y HistGradientBoosting para retornos o volatilidad futura. Búsqueda temporal de parámetros y predicciones walk-forward. |
| `volatility_forecast` | Validación fuera de muestra de GARCH, EWMA o segundo momento histórico mediante QLIKE y error cuadrático. |
| `validation` | CSCV y probabilidad de sobreajuste (PBO) para una cuadrícula de estrategias SMA. Exporta las particiones y los retornos de candidatos. |

Los módulos pueden ejecutarse individualmente, por ejemplo

```bash
python complete_analysis.py --tickers AAPL MSFT --modules garch volatility_forecast
python complete_analysis.py --config examples/research_config.json
```

Para el segundo comando, genera primero los datos sintéticos con `python examples/generate_demo_data.py`. El ejemplo ejecuta todos los módulos con factores ficticios.

### Configuración de investigación

Cada módulo temporal admite `window` con `start`, `end` inclusivos y `lookback` en sesiones. La ventana se aplica sobre los precios ya descargados. Para ampliar el histórico disponible, ajusta también `data`. Los módulos de cartera y Monte Carlo utilizan sesiones comunes. Cada bloque conserva sus parámetros independientes.

```json
{
  "modules": ["factor", "garch", "machine_learning", "validation"],
  "data": {"tickers": ["AAPL", "MSFT"], "period": "5y"},
  "factor": {"source": "csv", "path": "factores.csv", "columns": ["MKT", "SMB", "HML"], "risk_free_column": "RF"},
  "garch": {"variant": "egarch", "p": 1, "o": 1, "q": 1, "distribution": "t", "seed": 42},
  "machine_learning": {"model": "random_forest", "search_values": [3, 6, 10], "target": "volatility", "horizon": 5},
  "validation": {"blocks": 8, "max_splits": 100}
}
```

El CSV factorial requiere `Date` y retornos diarios decimales. Los factores deben estar expresados en exceso de la tasa libre de riesgo cuando corresponda. Si no se indica `risk_free_column`, se utiliza `risk_free_rate` anual dividido por las sesiones anuales. La fuente `market` utiliza un ticker de referencia como factor MKT. En la regresión factorial, la prueba usa factores contemporáneos observados y mide ajuste condicional, sin constituir una predicción negociable.

En GARCH, `o` controla el componente asimétrico. EGARCH multipaso utiliza simulaciones con `simulation_paths` y `seed`. En aprendizaje automático, `search_values` representa alpha para Ridge, profundidad máxima para Random Forest y número máximo de hojas para HistGradientBoosting. `train` y `test` cuentan observaciones supervisadas. Las etiquetas que terminan después de la fecha de decisión se excluyen del entrenamiento. La selección de parámetros usa una partición temporal interna purgada. Las predicciones de volatilidad corresponden a la raíz del promedio de retornos cuadrados futuros anualizado. Los horizontes solapados generan errores correlacionados.

CSCV evalúa combinaciones de bloques de retornos de estrategias ya simuladas. PBO mide la frecuencia con que el ganador de entrenamiento queda en la mitad inferior fuera de muestra. Las particiones CSCV pueden mezclar fechas pasadas y futuras y sirven como diagnóstico de selección. Para una evaluación causal utiliza también `advanced` o `machine_learning` con walk-forward.

### Datos y configuración

Los precios se descargan ajustados de Yahoo Finance. También se acepta `--csv archivo.csv` con columnas `Date,AAA,BBB`, o `--csv directorio` con un archivo `AAA.csv` por activo y columnas `Date,Close` y opcionalmente `Open,High,Low,Volume`. Los precios locales deben estar ajustados de forma coherente. ATR requiere High y Low; el análisis de volumen requiere Volume. Las fechas comunes se usan para correlaciones, simulación conjunta y optimización, sin rellenar precios ausentes. Para fechas personalizadas se usan `--start YYYY-MM-DD --end YYYY-MM-DD`, con fecha final inclusiva. Los archivos y las rutas relativas se resuelven desde el directorio de trabajo.

Los archivos JSON pueden ser parciales. `--init-config` genera todos los parámetros disponibles. Por ejemplo

```json
{
  "data": {"tickers": ["AAPL", "ORCL"], "period": "5y"},
  "modules": ["monte_carlo"],
  "monte_carlo": {
    "models": ["gbm", "bootstrap"], "simulations": 20000,
    "horizons": [21, 63, 252], "seed": 42, "confidence": 0.95,
    "weights": [0.6, 0.4]
  }
}
```

Los pesos de `historical` y `monte_carlo` son independientes, siguen el orden de los tickers y suman uno. Una lista vacía utiliza pesos iguales. Los retornos y tasas se expresan como fracciones decimales. VaR y CVaR se expresan como pérdidas con signo, por lo que pueden ser negativos cuando incluso la cola presenta ganancias.

La fuente fundamental `auto` consulta Yahoo si los precios son de Yahoo y faltan fichas manuales. Con `manual` o `yahoo` se elige explícitamente la fuente. Las fichas se introducen en `fundamental.assets`, con una entrada por ticker. El ejemplo incluido muestra los campos disponibles. `eps_growth` es una tasa decimal y PEG divide el PER por el crecimiento expresado en porcentaje. Para el DCF se requieren flujo libre para la empresa (`free_cash_flow`), deuda neta (`net_debt`) y número de acciones (`shares`). WACC debe superar el crecimiento terminal. `terminal_margin` permite calcular el flujo terminal a partir de ingresos proyectados. El precio se toma de la ficha o del último cierre disponible en análisis mixtos. El análisis fundamental aislado funciona sin conexión si se proporcionan los datos. Las fichas deben compartir moneda, escala y fecha de referencia. Yahoo proporciona estados actuales, con fechas registradas en `fundamental_fuentes.csv`. Si las monedas no coinciden se omiten los ratios cruzados. El ROIC usa una aproximación del capital invertido. Cuando existen partidas compatibles, el FCFF se estima con NOPAT, depreciación, capex y variación del capital circulante. El flujo libre reportado se conserva por separado. Revisa la clasificación de las partidas antes de utilizar el DCF. Los datos actuales de Yahoo no sirven como fundamentales históricos disponibles en cada fecha.

### Supuestos y validación

El backtest opera largo/efectivo con acciones fraccionarias. Las señales se ejecutan al cierre de la sesión siguiente y las posiciones se liquidan al final. Buy & Hold entra al primer cierre. Las comisiones son importes fijos en la moneda de los precios y el deslizamiento se aplica a cada operación. Los límites opcionales de pérdida y beneficio se evalúan al cierre y la salida se ejecuta al cierre siguiente. Tras activarse un límite, la estrategia espera a que la señal vuelva a cero antes de entrar de nuevo. La exposición se fija al abrir cada posición. La referencia Buy & Hold se calcula sobre el mismo intervalo de cada estrategia con exposición completa y sin esos límites. Los tramos walk-forward reinician el capital y pagan costes al abrir y cerrar.

La cartera histórica y la simulada mantienen los pesos iniciales mediante compra y mantenimiento. Markowitz utiliza retornos aritméticos y covarianza histórica anualizados, sin posiciones cortas. La optimización numérica puede fallar y el informe conserva el estado de cada punto de frontera. No se realiza conversión de divisas. Es necesario usar activos en una moneda común para combinar sus precios y rendimientos de forma interpretable.

El régimen es una clasificación por media móvil y umbral de volatilidad. Las simulaciones dependen del histórico y no garantizan resultados futuros. Las bandas de Monte Carlo son intervalos percentiles de resultados simulados. Las fichas fundamentales manuales no incorporan automáticamente datos históricos ni fechas de publicación. Para investigación histórica deben verificarse sus fechas y evitar información futura.

Las pruebas se ejecutan con `python -m unittest discover -v` y no requieren conexión a Internet.

## 1. Análisis de mercado: `market_analysis.py`

El análisis de mercado anterior se puede ejecutar directamente desde la terminal.

Ejemplos:

```bash
python market_analysis.py --help
python market_analysis.py
python market_analysis.py --tickers AAPL NVDA PLTR --period 1y --sims 10000
python market_analysis.py --tickers NVDA --period 5y --sims 50000
python market_analysis.py --tickers AAPL --start 2025-01-01 --end 2025-12-31
python market_analysis.py --tickers AAPL NVDA --period 3mo --methods gbm --horizons 1 3 6 --output results_3mo
```

No se debe combinar `--period` con `--start`. Las fechas se expresan como `YYYY-MM-DD`; la fecha final indicada se trata como inclusiva. Si no se indica periodo ni fecha inicial, se utiliza un histórico de cinco años.

| Argumento | Valor predeterminado | Descripción |
|---|---:|---|
| `--tickers` | AAPL ORCL PLTR UBS | Símbolos de Yahoo Finance |
| `--period` | 5y efectivo | `1mo`, `3mo`, `6mo`, `1y`, `2y`, `3y`, `5y`, `10y` o `max` |
| `--start`, `--end` | — | Intervalo personalizado |
| `--sims` | 50000 | Número de simulaciones por modelo, horizonte y activo |
| `--capital-usd` | 85 | Capital teórico invertido por activo en USD |
| `--fee-eur` | 1 | Comisión por operación en EUR |
| `--eurusd` | Automático | Tipo de cambio en USD por EUR; si se omite, se intenta descargar |
| `--horizons` | 1 3 6 12 24 | Horizontes futuros simulados, en meses |
| `--methods` | gbm bootstrap | Modelos que se ejecutan |
| `--seed` | 42 | Semilla aleatoria para reproducibilidad |
| `--chunk-size` | 2000 | Simulaciones procesadas en cada bloque para limitar memoria |
| `--output` | results | Carpeta de salida |
| `--fan-horizon` | 12 | Horizonte en meses del gráfico de trayectorias |

### Métricas históricas

| Métrica | Interpretación |
|---|---|
| Rentabilidad total | Variación porcentual entre el primer y último cierre del periodo |
| Rentabilidad anualizada | Tasa anual equivalente estimada a partir de las sesiones observadas |
| Volatilidad anualizada | Desviación típica de los rendimientos diarios, multiplicada por la raíz de 252 |
| Sharpe sin RF | Rendimiento medio anualizado dividido por volatilidad; supone tasa libre de riesgo igual a cero |
| Sortino aproximado sin RF | Rendimiento medio anualizado dividido por la desviación de los rendimientos negativos |
| Maximum drawdown | Mayor caída porcentual desde un máximo histórico previo de la curva de riqueza |
| Correlación | Relación lineal entre los rendimientos de los activos; no implica causalidad |

### Indicadores técnicos

`indicators.py` calcula:

- **SMA 50 y SMA 200:** medias móviles simples de 50 y 200 sesiones.
- **RSI 14:** índice de fuerza relativa con suavizado de Wilder. 30 y 70 son referencias habituales, no órdenes automáticas.
- **MACD 12/26/9:** diferencia entre EMA 12 y EMA 26, línea de señal EMA 9 e histograma.
- **Volatilidad 20:** desviación típica de los rendimientos logarítmicos de 20 sesiones, anualizada con raíz de 252.

Para calcular los indicadores, `market_analysis.py` descarga hasta 400 días naturales anteriores al comienzo del periodo visible. Ese histórico adicional sirve de calentamiento y no se incorpora a las métricas históricas ni a Monte Carlo. Si no hay datos suficientes, los valores iniciales quedan como `NaN`.

### Simulación Monte Carlo

- **GBM (Geometric Brownian Motion):** genera rendimientos logarítmicos mediante una distribución normal multivariante estimada con los datos históricos.
- **Bootstrap histórico:** remuestrea filas de rendimientos históricos. Al remuestrear las filas completas se conservan las relaciones observadas entre activos.

Los resultados incluyen rentabilidades netas simuladas, mediana, media, probabilidad de pérdida, percentiles 5 y 95, VaR 95 y CVaR 95. Las simulaciones son escenarios condicionados por los supuestos y datos utilizados; no son predicciones garantizadas. Aumentar el número de simulaciones reduce el error de muestreo, pero no corrige un modelo inadecuado ni elimina la incertidumbre.

### Archivos generados por `market_analysis.py`

En `results/` o en la carpeta indicada por `--output`:

| Archivo | Contenido |
|---|---|
| `precios_ajustados.csv` | Precios ajustados del periodo visible |
| `rendimientos_diarios.csv` | Rendimientos simples diarios |
| `metricas_historicas.csv` | Métricas históricas por activo |
| `resultados_monte_carlo.csv` | Resultados por activo, modelo y horizonte |
| `indicadores_tecnicos.csv` | Serie temporal de indicadores |
| `resumen_indicadores.csv` | Última observación disponible por activo |
| `01_historico_normalizado.png` | Evolución histórica con base común 100 |
| `02_correlaciones.png` | Matriz de correlación de rendimientos |
| `03_riesgo_rentabilidad_historica.png` | Comparación de volatilidad y rentabilidad anualizada |
| `04_distribuciones_<meses>m.png` | Distribuciones de rentabilidades netas simuladas |
| `05_trayectorias_<TICKER>_<modelo>.png` | Trayectorias simuladas y bandas de percentiles |
| `06_indicadores_tecnicos_<TICKER>.png` | Precio, medias móviles, RSI, MACD y volatilidad |

## 2. Backtesting histórico: `backtesting.py`

Este módulo simula una compra al inicio y una venta al final de uno o varios horizontes. No utiliza señales técnicas.

```bash
python backtesting.py --help
python backtesting.py --tickers AAPL NVDA --years 1 2 3 5
python backtesting.py --tickers AAPL --period 5y
python backtesting.py --tickers AAPL --start 2020-01-01 --end 2025-12-31
python backtesting.py --tickers AAPL --years 1 --capital-usd 85 --fee-eur 1
```

Se puede elegir **una única modalidad**: `--period`, `--years` o `--start/--end`. Si no se especifica ninguna, se utilizan 1, 2, 3 y 5 años. La comisión de compra y la de venta se convierten a USD con el tipo de cambio de cada fecha cuando se descarga EUR/USD; con `--eurusd` se puede fijar un tipo de cambio constante.

Salidas en `results_backtest/`:

- `backtest_multiactivo.csv`: resultados por activo y horizonte.
- `historico_multiactivo.csv`: precios históricos utilizados.
- `eurusd_historico.csv`: tipo de cambio utilizado.
- `horizontes_no_completados.csv`: solo si algún activo no tiene suficiente histórico.
- Gráficos de evolución de rentabilidad, precios normalizados, comparación de rentabilidad y maximum drawdown.

El capital indicado se invierte íntegramente en acciones fraccionadas; las comisiones se pagan aparte. El módulo compara el resultado histórico de mantener el activo, pero no demuestra que esa inversión fuera predecible en la fecha inicial.

## 3. Backtesting de estrategia: `strategy_backtesting.py`

Primera estrategia sistemática incorporada: **cruce de medias móviles (SMA) long/cash**.

- Si la SMA rápida supera a la SMA lenta, la estrategia pasa a estar invertida.
- Si la SMA rápida deja de superar a la lenta, pasa a efectivo.
- No abre posiciones cortas ni utiliza apalancamiento.
- La señal se calcula con el cierre de una sesión y se ejecuta en el cierre de la siguiente. La rentabilidad posterior se aplica a la posición que ya estaba abierta, evitando utilizar retrospectivamente el precio que generó la señal.
- Se cobra una comisión por cada compra o venta. Las comisiones se descuentan del capital de la estrategia y cualquier posición abierta se liquida al final.
- Se compara con Buy & Hold en el mismo activo y exactamente las mismas fechas.

Ejemplos:

```bash
python strategy_backtesting.py --help
python strategy_backtesting.py --tickers AAPL --period 5y
python strategy_backtesting.py --tickers AAPL NVDA --period 10y --fast-window 50 --slow-window 200
python strategy_backtesting.py --tickers PLTR --start 2020-01-01 --end 2025-12-31 --fast-window 20 --slow-window 100
python strategy_backtesting.py --tickers AAPL --period 5y --capital-usd 1000 --fee-eur 1 --eurusd 1.08
```

| Argumento | Predeterminado | Descripción |
|---|---:|---|
| `--tickers` | AAPL ORCL PLTR UBS | Activos que se analizarán |
| `--period` | 5y efectivo | Periodo histórico, con las opciones indicadas en `market_analysis.py` |
| `--start`, `--end` | — | Fechas personalizadas; no combinar con `--period` |
| `--fast-window` | 50 | Número de cierres de la SMA rápida |
| `--slow-window` | 200 | Número de cierres de la SMA lenta; debe ser mayor que la rápida |
| `--capital-usd` | 85 | Capital inicial de la cartera, en USD |
| `--fee-eur` | 1 | Comisión por transacción, en EUR |
| `--eurusd` | Automático | USD por EUR; se utiliza para convertir las comisiones |
| `--output` | results_strategy | Carpeta de salida |

La estrategia necesita histórico anterior para calentar las medias móviles. Cuando no existe suficiente histórico, ese activo se omite con un aviso.

Salidas en `results_strategy/`:

- `strategy_summary.csv`: métricas de la estrategia y de Buy & Hold.
- `strategy_equity_curves.csv`: evolución diaria del capital, posición y transacciones.
- `strategy_comparison_<TICKER>.png`: comparación gráfica de ambas curvas de capital.

Las métricas incluyen capital final, rentabilidad neta y anualizada, volatilidad anualizada, Sharpe con tasa libre de riesgo cero, maximum drawdown, tiempo en mercado, operaciones completas, número de transacciones y comisiones totales.

**Limitaciones de esta primera versión:** utiliza cierres diarios ajustados como aproximación; no modela ejecución intradía, bid-ask spread, slippage, impuestos ni restricciones de liquidez. Las comisiones son fijas y se descuentan del capital. El análisis completo incorpora validación walk-forward y búsqueda de parámetros. Probar muchos pares de medias y elegir el mejor usando todo el histórico puede producir sobreajuste.

## Pruebas y comprobaciones

Ejecutar desde la raíz del proyecto y con el entorno virtual activado:

```bash
python -m py_compile main.py menu.py market_analysis.py indicators.py backtesting.py strategy_backtesting.py
python -m unittest discover -v
```

Las pruebas utilizan series sintéticas y no necesitan descargar precios. Cubren los valores y casos límite de los indicadores, el retraso de las señales, el uso exclusivo de posiciones long/cash, el cobro de comisiones y la liquidación final. Para comprobar la integración con Yahoo Finance, ejecuta una prueba real con un solo ticker y un periodo corto.

## Git, entorno virtual y resultados

El archivo `.gitignore` excluye el entorno virtual, cachés y resultados generados. No subas `.venv/`, `__pycache__/`, `results/`, `results_backtest/` ni `results_strategy/` salvo que quieras versionar expresamente los datos de salida.

Comandos habituales:

```bash
git status
git diff
git add README.md .gitignore main.py menu.py market_analysis.py strategy_backtesting.py test_strategy_backtesting.py
git commit -m "Add SMA strategy backtesting and interactive menu"
git push
```

Si un directorio de resultados ya está versionado, añadirlo a `.gitignore` no lo elimina del repositorio. Solo en ese caso, deja los archivos locales y retíralos del índice con `git rm -r --cached results results_backtest results_strategy` (omite los directorios que no estén versionados), y después crea un commit.

## Hoja de ruta

1. Ampliar las fuentes fundamentales con datos históricos disponibles en cada fecha.
2. Incorporar costes de cartera y escenarios de estrés.
3. Ampliar las pruebas de robustez y los modelos de investigación.

## Limitaciones generales

Yahoo Finance puede modificar, retrasar o retirar datos. Deben verificarse los símbolos, ajustes corporativos y calendarios. Las simulaciones no capturan necesariamente cambios estructurales ni eventos extremos. No se modelan impuestos ni liquidez de mercado. Los scripts anteriores al análisis completo tienen sus propios supuestos de costes.

Antes de considerar una inversión hay que estudiar también la empresa, sus estados financieros, valoración, competidores, sector, riesgos y horizonte temporal. Quant Lab es una herramienta educativa y no asesoramiento financiero.

### Monitor continuo de mercado estadounidense

Instala las dependencias con `python -m pip install -r requirements.txt`.

```bash
python market_monitor.py --once
python market_monitor.py --risk conservador
python market_monitor.py --risk agresivo --open-minutes 15
```

El monitor se mantiene activo hasta pulsar Ctrl+C. Consulta el calendario regular estadounidense y se actualiza cada 15 minutos durante la sesión y cada hora fuera de ella, adelantando la siguiente consulta a la apertura si corresponde. El ordenador debe permanecer encendido y conectado. No envía órdenes.

Selecciona hasta 50 valores del Nasdaq-100 y 50 del S&P 500 por capitalización, eliminando símbolos repetidos. Obtiene las listas de Wikipedia y las capitalizaciones de Yahoo Finance. La primera consulta puede ser lenta. Las listas se guardan durante 24 horas. Si faltan capitalizaciones, el informe indica que la selección es provisional. Las clases de acciones distintas conservan sus símbolos.

El ranking combina momentum de 20 sesiones, volatilidad histórica, titulares recientes analizados con VADER en inglés y objetivos de precio de analistas cuando están disponibles. El perfil cambia la penalización por volatilidad. Las noticias y objetivos se almacenan hasta una hora. Los datos ausentes aportan cero a la puntuación y se muestran como ausentes. Los precios diarios pueden actualizarse con retraso durante la sesión. Las puntuaciones son heurísticas y no constituyen predicciones validadas.

Abre `results_monitor/latest.html` para acceder al último informe. Cada ejecución conserva su HTML, gráfico, ranking CSV, noticias e incidencias. Para utilizar un universo verificado, pasa `--universe-file universo.json` con el formato `{"groups":{"nasdaq":["AAPL"],"sp500":["MSFT"]}}`. En ese caso se utilizan los símbolos del archivo.

### Laboratorio de estrategias

En el menú principal, la opción 4 ejecuta el laboratorio junto al backtest. El análisis completo también lo incluye cuando se selecciona el módulo `backtest`, incluido el perfil Simple.

El laboratorio compara las estrategias configuradas con comisiones y deslizamiento. Selecciona por Sharpe en ventanas de entrenamiento y evalúa cada selección en el tramo posterior. Las ventanas se configuran mediante `advanced.train` y `advanced.test`. Los resultados incluyen candidatos en la reserva final, diferencias entre Sharpe de entrenamiento y prueba, tramos walk-forward y curva de capital. Cada tramo cierra la posición al finalizar e incorpora los costes de esa salida.

Los módulos de cartera, factores, GARCH, regresión, aprendizaje automático, predicción de volatilidad y validación ya están disponibles en el perfil Simple del análisis completo y en el análisis individual. La detección CSCV de sobreajuste existente estudia combinaciones de medias móviles. El laboratorio utiliza las estrategias integradas y sus parámetros configurables, incluidas las combinaciones. Un histórico corto puede impedir completar las ventanas solicitadas. Una rentabilidad histórica positiva no garantiza resultados futuros.

### Monitor profundo continuo

Selecciona la opción 5 del menú principal. Elige el perfil de riesgo y el capital de referencia. También puedes iniciar el monitor directamente.

```bash
python market_monitor.py --deep --risk conservador --capital 10000
python market_monitor.py --deep --once
```

Cada ciclo analiza hasta 50 valores del Nasdaq-100 y 50 del S&P 500 por capitalización, eliminando símbolos repetidos. Utiliza hasta cinco años de precios diarios, noticias y objetivos de analistas. Ejecuta indicadores técnicos, modelos factoriales frente a SPY, regresiones, GARCH, validación de volatilidad, aprendizaje automático, CSCV y el laboratorio walk-forward. El informe presenta el riesgo relativo, el retorno previsto a 21 sesiones, errores fuera de muestra e incidencias. Incluye una cartera ilustrativa de cinco valores y sus importes cuando la optimización es viable.

Los ciclos pueden tardar minutos u horas según el equipo y las fuentes. Al terminar, espera hasta la siguiente actualización según el calendario de mercado. El equipo debe permanecer encendido y el proceso activo. Ctrl+C detiene el monitor. Los informes se guardan en `results_monitor/` y `latest.html` enlaza al último.

Las previsiones son estimaciones experimentales. El ranking de riesgo mide riesgo relativo observado y el de potencial utiliza una previsión de retorno a 21 sesiones. Los resultados pueden fallar por cambios de mercado, datos incompletos y sesgo de supervivencia. Revisa las métricas fuera de muestra y los errores antes de tomar decisiones. No se envían órdenes.
