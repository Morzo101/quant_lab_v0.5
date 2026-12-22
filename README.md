# Quant Lab Multiactivo (Fedora + VS Code)

Proyecto de investigación cuantitativa en Python para AAPL, ORCL, PLTR y UBS.
Incluye histórico ajustado, métricas de riesgo, correlaciones, GBM, bootstrap
histórico multivariante, costes de compra/venta y gráficos.

## 1. Requisitos

- Fedora Linux
- Python 3.10 o superior
- Conexión a Internet para descargar datos de Yahoo Finance
- VS Code (opcional; también funciona desde terminal)

## 2. Instalación

Descomprime el ZIP y abre la carpeta `quant_lab_multiactivo` en VS Code.

En el terminal integrado:

```bash
sudo dnf install python3 python3-pip
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

En VS Code, selecciona el intérprete:
`Ctrl+Shift+P` → `Python: Select Interpreter` → `.venv/bin/python`.

## 3. Ejecución solicitada

```bash
python main.py --tickers AAPL ORCL PLTR UBS --period 5y \
  --sims 50000 --capital-usd 85 --fee-eur 1 \
  --horizons 1 3 6 12 24 --fan-horizon 12
```

El programa descarga EUR/USD (`EURUSD=X`) para convertir la comisión en euros a
dólares. Si la descarga falla, puedes introducir manualmente el cambio:

```bash
python main.py --tickers AAPL ORCL PLTR UBS --period 5y \
  --sims 50000 --capital-usd 85 --fee-eur 1 --eurusd 1.08
```

`--eurusd` significa USD por EUR, no EUR por USD.

## 4. Archivos generados

Se crea `results/` con:
- `precios_ajustados.csv`: precios históricos ajustados.
- `rendimientos_diarios.csv`: rendimientos logarítmicos diarios.
- `metricas_historicas.csv`: rentabilidad, volatilidad, Sharpe, Sortino y drawdown.
- `resultados_monte_carlo.csv`: resultados por activo, modelo y horizonte.
- `01_historico_normalizado.png`: evolución relativa base 100.
- `02_correlaciones.png`: correlación de rendimientos.
- `03_riesgo_rentabilidad_historica.png`: dispersión riesgo/rentabilidad.
- `04_distribuciones_12m.png`: distribuciones de rentabilidad neta a 12 meses.
- `05_trayectorias_<TICKER>_<MODELO>.png`: caminos y bandas de percentiles.

## 5. Supuestos y limitaciones

- Todos los precios se analizan en USD. `UBS` es el ADR negociado en NYSE en USD.
  Para analizar la cotización suiza en CHF, sustituye el ticker por `UBSG.SW`;
  en ese caso se debe ampliar el modelo para convertir CHF a USD.
- Capital de 85 USD aplicado a cada activo por separado en la comparación.
- Se permiten acciones fraccionadas.
- La comisión de 1 EUR se cobra al comprar y otros 1 EUR al vender.
- La comisión se convierte a USD usando el último EUR/USD descargado.
- El ROI neto descuenta las comisiones y usa como base el desembolso inicial
  (capital más comisión de compra).
- GBM estima media y covarianza de rendimientos logarítmicos diarios y supone
  dinámica estacionaria y aproximadamente normal.
- Bootstrap remuestrea filas completas de rendimientos históricos para conservar
  la correlación contemporánea entre activos.
- Los escenarios no son predicciones. No incluyen impuestos, spread, slippage,
  riesgo de liquidez, cambios de régimen ni eventos corporativos futuros.
- Sharpe/Sortino históricos son aproximaciones sin tasa libre de riesgo.
- La métrica `sharpe_terminal_aprox` es solo media/desviación de resultados
  terminales simulados; no es el Sharpe clásico de una serie temporal.

## 6. Anthropic

Anthropic es una empresa privada y no dispone de un ticker bursátil público.
No se puede simular directamente el precio de sus acciones con datos de mercado.
Se pueden estudiar empresas cotizadas relacionadas, pero no son equivalentes
a tener exposición directa a Anthropic.

## 7. Interpretación

No elijas un activo solo por la rentabilidad media simulada. Examina también:
- probabilidad de terminar con pérdidas;
- percentil 5 y CVaR 95%;
- volatilidad y drawdown históricos;
- sensibilidad al periodo elegido;
- diferencia entre GBM y bootstrap;
- efecto de comisiones sobre un capital pequeño.

Este proyecto es educativo y no constituye asesoramiento financiero.
