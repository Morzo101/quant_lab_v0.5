# Quant Lab — actualización multiactivo y periodos configurables

Esta actualización modifica únicamente `main.py` y `backtesting.py`.

## Qué incorpora

- Tickers configurables desde terminal: por ejemplo `IONQ TSM NVDA`.
- Periodos históricos `1mo`, `3mo`, `6mo`, `1y`, `2y`, `3y`, `5y`, `10y` y `max`.
- Fechas personalizadas mediante `--start` y `--end` (formato `YYYY-MM-DD`).
- Backtesting de un periodo concreto o de varios horizontes en años.
- Descarga individual de tickers, tolerancia a fallos de un símbolo y alineación de sesiones para Monte Carlo multivariante.
- Rendimientos logarítmicos para los modelos GBM y Bootstrap, coherentes con la capitalización exponencial.
- Se conservan las salidas CSV, métricas y gráficos existentes, con nombres de periodo en backtesting.

## Aplicar mediante Git

Desde la carpeta raíz del repositorio, coloca `quant_lab_update.patch` ahí y ejecuta:

```bash
git status
git apply --check quant_lab_update.patch
git apply quant_lab_update.patch
python -m py_compile main.py backtesting.py
git diff --check
git diff
```

Si `git apply --check` informa de conflictos, no fuerces la aplicación: puede que los archivos del repositorio hayan cambiado respecto a los adjuntos usados para preparar este parche.

## Ejemplos: Monte Carlo

```bash
python main.py --tickers IONQ TSM NVDA --period 3mo --sims 50000 --horizons 1 3 6 12
python main.py --tickers NVDA --start 2026-09-01 --end 2026-12-01 --methods bootstrap
```

Por defecto se ejecutan GBM y Bootstrap. Puedes seleccionar uno con `--methods gbm` o `--methods bootstrap`.

## Ejemplos: backtesting

```bash
python backtesting.py --tickers IONQ TSM NVDA --period 3mo --capital-usd 85 --fee-eur 1
python backtesting.py --tickers NVDA --start 2026-09-01 --end 2026-12-01 --capital-usd 85 --fee-eur 1
python backtesting.py --tickers AAPL ORCL PLTR UBS --years 1 2 3 5
```

Las fechas de `--start` y `--end` se interpretan como incluidas. Si se omite `--end`, se utiliza la fecha actual. En backtesting, la entrada se realiza en la primera sesión bursátil disponible a partir de `--start`, y la salida en la última sesión hasta `--end`.

## Prueba real de descarga y commit

Después de activar tu entorno virtual y tener instaladas las dependencias (`yfinance`, `pandas`, `numpy`, `matplotlib`), prueba primero con 2 o 3 activos y un periodo corto. Cuando los resultados estén revisados:

```bash
git add main.py backtesting.py
git commit -m "Add configurable multi-asset periods"
```

Este entorno no tiene `yfinance` ni acceso a tu repositorio remoto, por lo que las pruebas aquí verifican sintaxis, cálculos, gráficos y ejecución con datos sintéticos; la descarga real de Yahoo Finance debe comprobarse en tu Fedora.

## Supuestos conservados

- El capital indicado se invierte en cada activo por separado; las comisiones se pagan aparte.
- Se permiten acciones fraccionadas.
- Las comisiones se expresan en EUR y se convierten a USD usando EUR/USD.
- No se incluyen impuestos, spread, slippage ni otros costes del bróker.
- Los resultados cuantitativos son escenarios y backtests, no predicciones ni recomendaciones de inversión.
