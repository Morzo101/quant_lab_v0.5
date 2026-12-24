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

También incluye pruebas unitarias para los indicadores y el motor de backtesting de estrategias.

## Requisitos e instalación

- Python 3.10 o posterior.
- Conexión a Internet para descargar datos de Yahoo Finance.
- Git, si se desea clonar el repositorio.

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

Este es el comando recomendado para el usuario: `main.py` abre el menú principal y permite volver a elegir una función después de cada ejecución. También se puede iniciar directamente con `python menu.py`. El menú solicita tickers, periodo, capital, comisiones y demás parámetros. Pulsar **Enter** conserva el valor predeterminado que aparece entre corchetes.

| Opción | Función |
|---|---|
| 1 | Análisis de mercado, indicadores y Monte Carlo |
| 2 | Backtesting histórico Buy & Hold |
| 3 | Backtesting de estrategia SMA frente a Buy & Hold |
| 4 | Análisis fundamental — futuro |
| 5 | Optimización de carteras — futuro |
| 6 | Análisis cuantitativo completo / Deep Research — futuro |
| 0 | Salir |

Para automatización o uso avanzado también se pueden ejecutar directamente los módulos, como se explica en las secciones siguientes.

El menú ejecuta los módulos de análisis como procesos independientes con el mismo intérprete de Python con el que se ha iniciado Quant Lab. Por tanto, si el entorno `.venv` está activo, todos los módulos utilizarán sus dependencias. `main.py` es únicamente el lanzador; `menu.py` contiene la interfaz interactiva.

## 1. Análisis de mercado: `market_analysis.py`

El análisis de mercado se puede ejecutar desde la opción 1 del menú o directamente desde la terminal.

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

**Limitaciones de esta primera versión:** utiliza cierres diarios ajustados como aproximación; no modela ejecución intradía, bid-ask spread, slippage, impuestos ni restricciones de liquidez. Las comisiones son fijas y se descuentan del capital. No hay validación walk-forward ni optimización de parámetros todavía. Probar muchos pares de medias y elegir el mejor usando todo el histórico puede producir sobreajuste.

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

1. Ampliar el backtesting con estrategias RSI y MACD, benchmark, métricas de rotación y costes más realistas.
2. Incorporar validación temporal *in-sample/out-of-sample* y *walk-forward* para reducir sobreajuste.
3. Añadir análisis fundamental: estados financieros, ratios, crecimiento, márgenes y valoración, con fuentes y fechas trazables.
4. Desarrollar optimización de carteras: frontera eficiente, límites por activo, volatilidad, drawdown y costes.
5. Añadir factores, modelos de volatilidad, regímenes de mercado, stress testing y experimentos reproducibles.
6. Construir el modo **Deep Research** que coordine todos los módulos y genere un informe exhaustivo. Será intensivo en cálculo cuando sea necesario, pero priorizará la calidad de datos y la validación metodológica antes que el consumo de recursos.

## Limitaciones generales

Yahoo Finance puede modificar, retrasar o retirar datos; los símbolos, ajustes corporativos y calendarios deben verificarse. Las simulaciones dependen de la muestra histórica y no capturan necesariamente noticias, cambios estructurales ni eventos extremos. No se incluyen impuestos, spread ni slippage en los módulos actuales. Un resultado histórico favorable no garantiza resultados futuros.

Antes de considerar una inversión hay que estudiar también la empresa, sus estados financieros, valoración, competidores, sector, riesgos y horizonte temporal. Quant Lab es una herramienta educativa y no asesoramiento financiero.
