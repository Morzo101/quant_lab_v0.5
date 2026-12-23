# Quant Lab — Guía de uso

## 1. Descripción

Quant Lab es un proyecto de análisis cuantitativo de acciones desarrollado en Python. Utiliza datos históricos de Yahoo Finance para estudiar activos financieros, calcular métricas de riesgo y realizar simulaciones mediante modelos Monte Carlo.

**Modelos implementados:**
- Geometric Brownian Motion (GBM).
- Historical Bootstrap.
- Backtesting histórico.
- Análisis de rentabilidad y riesgo.

## 2. Instalación y configuración

Activar el entorno virtual:

```bash
source .venv/bin/activate
```

Instalar dependencias:

```bash
pip install -r requirements.txt
```

Si todavía no existe `requirements.txt`:

```bash
pip install yfinance pandas numpy matplotlib
```

## 3. Monte Carlo

El programa `main.py` permite analizar cualquier acción compatible con Yahoo Finance.

### Comando básico

```bash
python main.py --tickers NVDA --period 1y
```

### Analizar varias acciones

```bash
python main.py --tickers AAPL NVDA TSM IONQ PLTR --period 1y
```

### Seleccionar periodo histórico

```bash
python main.py --tickers NVDA --period 3mo
python main.py --tickers NVDA --period 6mo
python main.py --tickers NVDA --period 1y
python main.py --tickers NVDA --period 5y
```

### Fechas personalizadas

```bash
python main.py --tickers NVDA --start 2025-01-01 --end 2026-01-01
```

### Seleccionar modelo

GBM:

```bash
python main.py --tickers NVDA --period 1y --method gbm
```

Bootstrap:

```bash
python main.py --tickers NVDA --period 1y --method bootstrap
```

### Configurar simulaciones y horizontes

```bash
python main.py --tickers NVDA --period 3mo --sims 50000 --horizons 1 3 6 12
```

Parámetros:
- `--tickers`: acciones que se quieren analizar.
- `--period`: periodo histórico.
- `--start`: fecha inicial personalizada.
- `--end`: fecha final personalizada.
- `--method`: modelo de simulación, GBM o Bootstrap.
- `--sims`: número de simulaciones.
- `--horizons`: horizontes futuros en meses.
- `--capital-usd`: capital asignado a cada activo.
- `--fee-eur`: comisión por operación en euros.
- `--eurusd`: tipo de cambio manual USD/EUR.

**Nota:** si no se especifica un modelo, el programa ejecuta ambos modelos.

## 4. Backtesting histórico

El programa `backtesting.py` permite simular cuánto habría ganado o perdido una inversión realizada en el pasado.

### Comando básico

```bash
python backtesting.py --tickers NVDA --period 3mo
```

### Analizar varias acciones

```bash
python backtesting.py --tickers AAPL NVDA TSM IONQ --period 1y
```

### Seleccionar capital y comisiones

```bash
python backtesting.py --tickers NVDA --period 1y --capital-usd 85 --fee-eur 1
```

### Comparar diferentes horizontes históricos

```bash
python backtesting.py --tickers NVDA --years 1 2 3 5
```

### Fechas personalizadas

```bash
python backtesting.py --tickers NVDA --start 2025-01-01 --end 2026-01-01
```

Parámetros:
- `--tickers`: acciones que se quieren analizar.
- `--period`: periodo de inversión histórico.
- `--years`: horizontes expresados en años.
- `--start`: fecha inicial personalizada.
- `--end`: fecha final personalizada.
- `--capital-usd`: capital invertido.
- `--fee-eur`: comisión de compra y venta.
- `--eurusd`: tipo de cambio manual.

## 5. Ejemplos habituales

### Analizar NVIDIA durante tres meses

```bash
python main.py --tickers NVDA --period 3mo --sims 50000
```

### Comparar IonQ, TSMC y NVIDIA

```bash
python main.py --tickers IONQ TSM NVDA --period 1y --sims 50000
```

### Estudiar una cartera tecnológica

```bash
python main.py --tickers AAPL MS


Parámetro	Valor predeterminado	Función
--tickers	AAPL ORCL PLTR UBS	Acciones que queremos estudiar.
--period	5 años	Periodo histórico descargado.
--start	Ninguno	Fecha inicial personalizada.
--end	Ninguno	Fecha final personalizada.
--sims	50.000	Número de simulaciones Monte Carlo.
--capital-usd	85	Capital teórico invertido en cada acción.
--fee-eur	1	Comisión por operación, en euros.
--eurusd	Automático	Tipo de cambio USD por EUR, si queremos introducirlo manualmente.
--horizons	1, 3, 6, 12, 24	Horizontes de simulación en meses.
--methods	GBM y Bootstrap	Modelos estadísticos que queremos ejecutar.
--seed	42	Semilla para reproducir las simulaciones.
--chunk-size	2.000	Simulaciones procesadas en cada bloque.
--output	results	Carpeta donde se guardan los resultados.
--fan-horizon	12	Horizonte en meses del gráfico de trayectorias.