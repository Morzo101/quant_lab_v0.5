# Quant Lab

Laboratorio personal de análisis cuantitativo de acciones con Python. Proyecto educativo para aprender inversión, estadística, simulación y buenas prácticas de ingeniería de software.

## Funcionalidades

- Descarga de precios ajustados mediante Yahoo Finance (`yfinance`).
- Análisis multiactivo, rentabilidad, volatilidad, Sharpe, Sortino y drawdown.
- Correlaciones entre rendimientos y comparación de riesgo y rentabilidad.
- Simulaciones Monte Carlo mediante GBM y bootstrap histórico.
- Indicadores técnicos: RSI, MACD, SMA50, SMA200 y volatilidad móvil.
- Backtesting histórico de compra y mantenimiento (buy-and-hold).
- Exportación de resultados a CSV y gráficos PNG.
- Pruebas unitarias de indicadores con datos sintéticos.

## Requisitos e instalación

Python 3.10 o posterior, conexión a Internet para descargar precios y Git si se desea clonar el repositorio. Compatible con Linux, macOS y Windows; crea un entorno virtual distinto en cada equipo (importaante para evitar errores).

```bash
git clone <URL_DEL_REPOSITORIO>
cd <CARPETA_DEL_PROYECTO>
python -m venv .venv
```

En Linux y macOS (si es necesario, usa `python3` en los comandos de bash en lugar de `python`):

```bash
source .venv/bin/activate
```

En Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Instalar dependencias:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si todavía no existe `requirements.txt`, instalar con `python -m pip install yfinance pandas numpy matplotlib` y crear el archivo con esos cuatro nombres, uno por línea.

## Estructura

```text
.
├── main.py                 # Análisis histórico, indicadores y Monte Carlo
├── indicators.py           # Cálculos reutilizables de indicadores
├── backtesting.py          # Simulación histórica buy-and-hold
├── tests/
│   └── test_indicators.py   # Pruebas unitarias
├── requirements.txt        # Dependencias
├── README.md
├── results/                # Resultados de main.py
└── results_backtest/       # Resultados de backtesting.py
```

## Análisis principal

```bash
python main.py
python main.py --help
python main.py --tickers AAPL NVDA PLTR --period 1y --sims 10000
python main.py --tickers NVDA --period 5y --sims 50000
python main.py --tickers AAPL --start 2025-01-01 --end 2025-12-31
python main.py --tickers AAPL NVDA --period 3mo --methods gbm --horizons 1 3 6 --output results_3mo
```

No combinar `--period` con `--start`. Las fechas inicial y final son inclusivas. Si no se indica periodo ni fecha inicial, se usan cinco años. Los horizontes son meses futuros simulados, no el histórico descargado.

| Argumento | Predeterminado | Descripción |
|---|---|---|
| `--tickers` | AAPL ORCL PLTR UBS | Símbolos de Yahoo Finance |
| `--period` | 5y efectivo | 1mo, 3mo, 6mo, 1y, 2y, 3y, 5y, 10y o max |
| `--start`, `--end` | Sin fechas | Intervalo personalizado YYYY-MM-DD |
| `--sims` | 50000 | Número de simulaciones |
| `--capital-usd` | 85 | Capital teórico por activo en USD |
| `--fee-eur` | 1 | Comisión por operación en EUR |
| `--eurusd` | Automático | USD por EUR; permite fijar el cambio |
| `--horizons` | 1 3 6 12 24 | Horizontes en meses |
| `--methods` | gbm bootstrap | Modelos a ejecutar |
| `--seed` | 42 | Semilla para reproducibilidad |
| `--chunk-size` | 2000 | Tamaño de bloque de simulación |
| `--output` | results | Carpeta de salida |
| `--fan-horizon` | 12 | Meses del gráfico de trayectorias |

## Métricas e indicadores

| Métrica | Interpretación |
|---|---|
| Rentabilidad total y anualizada | Crecimiento histórico y tasa anual equivalente |
| Volatilidad anualizada | Dispersión de rendimientos diarios escalada por raíz de 252 |
| Sharpe sin tasa libre de riesgo | Media anualizada dividida por volatilidad |
| Sortino aproximado | Media anualizada respecto a dispersión de rendimientos negativos |
| Maximum drawdown | Mayor caída desde un máximo previo |
| Correlación | Relación lineal entre rendimientos de activos |
| RSI 14 | Fuerza relativa con suavizado de Wilder; 30 y 70 son referencias, no órdenes |
| MACD 12/26/9 | Diferencia de EMA, señal e histograma |
| SMA 50 y 200 | Promedios móviles de 50 y 200 cierres |
| Volatilidad móvil 20 | Desviación de retornos logarítmicos de 20 sesiones, anualizada |

Para los indicadores se descargan hasta 400 días naturales previos al periodo visible como calentamiento. No se incluyen en las métricas históricas ni en Monte Carlo. Si no hay suficientes sesiones, algunos valores serán NaN. Los indicadores describen el pasado y no garantizan movimientos futuros.

## Modelos Monte Carlo

- **GBM:** genera escenarios a partir de parámetros estimados de rendimientos logarítmicos.
- **Bootstrap:** remuestrea rendimientos históricos; el muestreo conjunto conserva relaciones entre activos en cada fila.

Se consideran comisiones de compra y venta y conversión EUR/USD. Más simulaciones reducen el error de muestreo, no la incertidumbre del modelo. Los percentiles son de escenarios simulados, no garantías de precios futuros.

## Resultados de main.py

En `results/` o la carpeta elegida con `--output`:

| Archivo | Contenido |
|---|---|
| `precios_ajustados.csv` | Precios del periodo visible |
| `rendimientos_diarios.csv` | Rendimientos simples |
| `metricas_historicas.csv` | Rentabilidad y métricas de riesgo |
| `resultados_monte_carlo.csv` | Resultados por activo, modelo y horizonte |
| `indicadores_tecnicos.csv` | Serie diaria de indicadores |
| `resumen_indicadores.csv` | Última observación de cada activo |

### Gráficos y lectura

1. `01_historico_normalizado.png`: compara el crecimiento desde una base común de 100.
2. `02_correlaciones.png`: matriz de correlación de rendimientos; valores cercanos a 1 indican relación positiva.
3. `03_riesgo_rentabilidad_historica.png`: volatilidad en el eje horizontal y rentabilidad anualizada en el vertical.
4. `04_distribuciones_<meses>m.png`: densidad de rentabilidades netas simuladas; la línea cero marca el equilibrio.
5. `05_trayectorias_<TICKER>_<modelo>.png`: caminos simulados y bandas de percentiles; la dispersión aumenta con la incertidumbre.
6. `06_indicadores_tecnicos_<TICKER>.png`: precio y medias, RSI, MACD y volatilidad móvil. Interpretar conjuntamente, no como señales automáticas.

## Backtesting

```bash
python backtesting.py --help
python backtesting.py --tickers AAPL NVDA --years 1 2 3 5
python backtesting.py --tickers AAPL --years 1 --capital-usd 85 --fee-eur 1
```

`--years` indica horizontes históricos en años. También se admiten `--eurusd` y `--output`. Por defecto se guarda en `results_backtest/`: `backtest_multiactivo.csv`, `historico_multiactivo.csv`, gráficos y, si corresponde, `horizontes_no_completados.csv`. Es una comparación buy-and-hold, no una estrategia RSI/MACD.

## Pruebas

```bash
python -m py_compile main.py indicators.py backtesting.py
python -m unittest discover -s tests -v
```

Las pruebas de indicadores usan datos sintéticos sin conexión. Para comprobar la integración con Yahoo Finance, ejecutar un análisis real con pocas simulaciones.

## Git y resultados locales

No subir `.venv/`, `__pycache__/`, `results/` ni `results_backtest/` salvo que se quiera versionar resultados expresamente. Añadirlos a `.gitignore`. Si ya están versionados, ignorarlos no basta: usar `git rm -r --cached results` (y análogamente para otras carpetas), sin borrar los archivos locales.

```bash
git status
git diff
git add README.md
git commit -m "Document technical indicators and analysis workflow"
git push
```

Añadir también los scripts y pruebas si aún no se han versionado, revisando antes los cambios.

## Hoja de ruta

- Análisis fundamental: estados financieros, ratios y valoración.
- Backtesting de estrategias técnicas con costes y prevención de sesgos.
- Optimización de carteras y análisis de escenarios.
- Documentación matemática y pruebas adicionales.

## Limitaciones

Los datos pueden contener errores o faltar. Las simulaciones dependen del histórico y no incorporan todos los riesgos como noticias muy recientes, impuestos, spread ni deslizamiento. Los indicadores no sustituyen el análisis del negocio ni de su valoración. Proyecto educativo, no asesoramiento financiero real. Antes de invertir realiza un análisis tambien de la empresa, su situación, empresas similares, mercado y de los posibles riesgos.
