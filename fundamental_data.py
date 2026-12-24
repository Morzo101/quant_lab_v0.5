"""Datos fundamentales actuales con procedencia y unidades explícitas."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd


def finite_number(value):
    if isinstance(value, (int, float, np.number)) and not isinstance(value, bool) and np.isfinite(value):
        return float(value)
    return None


def extract_yahoo(info: dict, income: pd.DataFrame, balance: pd.DataFrame,
                  cashflow: pd.DataFrame | None = None) -> tuple[dict, dict]:
    """Convierte una instantánea de Yahoo a campos del motor fundamental."""
    quote_currency = info.get("currency")
    financial_currency = info.get("financialCurrency")
    same_currency = bool(quote_currency and financial_currency and quote_currency == financial_currency)
    fields = {}
    fcff_method = "No disponible"

    def put(key, value):
        number = finite_number(value)
        if number is not None:
            fields[key] = number
        return number

    def statement(table, names, column=0):
        if not isinstance(table, pd.DataFrame) or table.empty or len(table.columns) <= column:
            return None
        ordered = table.reindex(columns=sorted(table.columns, reverse=True))
        for name in names:
            if name in ordered.index:
                value = finite_number(ordered.loc[name].iloc[column])
                if value is not None:
                    return value
        return None

    def statement_date(table):
        if not isinstance(table, pd.DataFrame) or table.empty:
            return None
        return str(max(table.columns))

    put("price", info.get("currentPrice") or info.get("regularMarketPrice"))
    put("shares", info.get("sharesOutstanding"))
    if quote_currency:
        put("dividend_per_share", info.get("dividendRate"))
    if same_currency:
        eps = statement(income, ("Diluted EPS", "Basic EPS"))
        if eps is None:
            eps = info.get("trailingEps")
        eps = put("eps", eps)
        previous_eps = statement(income, ("Diluted EPS", "Basic EPS"), 1)
        if eps is not None and previous_eps is not None and previous_eps > 0:
            put("eps_growth", eps / previous_eps - 1)
        put("book_value_per_share", info.get("bookValue"))
        put("enterprise_value", info.get("enterpriseValue"))
        put("ebitda", statement(income, ("EBITDA", "Normalized EBITDA")) or info.get("ebitda"))
        net_income = statement(income, ("Net Income Common Stockholders", "Net Income"))
        put("net_income", net_income if net_income is not None else info.get("netIncomeToCommon"))
        equity = put("equity", statement(balance, ("Stockholders Equity", "Total Equity Gross Minority Interest")))
        revenue = put("revenue", statement(income, ("Total Revenue",)))
        put("previous_revenue", statement(income, ("Total Revenue",), 1))
        put("gross_profit", statement(income, ("Gross Profit",)))
        operating = put("operating_income", statement(income, ("Operating Income", "Total Operating Income As Reported")))
        debt = put("debt", statement(balance, ("Total Debt",)))
        cash = put("cash", statement(balance, ("Cash Cash Equivalents And Short Term Investments",
                                               "Cash And Cash Equivalents")))
        put("current_assets", statement(balance, ("Current Assets", "Total Current Assets")))
        put("current_liabilities", statement(balance, ("Current Liabilities", "Total Current Liabilities")))
        put("reported_free_cash_flow", info.get("freeCashflow"))
        tax = statement(income, ("Tax Provision",))
        pretax = statement(income, ("Pretax Income", "Income Before Tax"))
        if operating is not None and tax is not None and pretax and 0 <= tax / pretax <= 1:
            nopat = put("nopat", operating * (1 - tax / pretax))
            if (isinstance(cashflow, pd.DataFrame) and not cashflow.empty and
                    isinstance(income, pd.DataFrame) and not income.empty and
                    max(cashflow.columns) == max(income.columns)):
                depreciation = statement(cashflow, ("Depreciation And Amortization", "Depreciation Amortization Depletion"))
                capex = statement(cashflow, ("Capital Expenditure", "Capital Expenditures"))
                working_capital = statement(cashflow, ("Change In Working Capital", "Changes In Working Capital"))
                if depreciation is not None and capex is not None and capex <= 0 and working_capital is not None:
                    put("free_cash_flow", nopat + depreciation + capex + working_capital)
                    fcff_method = "NOPAT + depreciación y amortización + capex firmado + cambio de capital circulante"
        if equity is not None and debt is not None and cash is not None:
            put("net_debt", debt - cash)
            if equity + debt - cash > 0:
                put("invested_capital", equity + debt - cash)
    metadata = {"moneda_cotizacion": quote_currency, "moneda_financiera": financial_currency,
                "fecha_estado_resultados": statement_date(income),
                "fecha_balance": statement_date(balance),
                "fecha_flujos": statement_date(cashflow), "metodo_fcff": fcff_method,
                "nota": ("ROIC aproximado con patrimonio + deuda - caja. Verificar los supuestos de FCFF para DCF."
                         if same_currency else
                         "Monedas distintas o desconocidas. Se omiten ratios financieros cruzados y DCF automático.")}
    return fields, metadata


def yahoo_fundamentals(tickers: list[str], overrides: dict, factory=None):
    """Descarga opcional de datos actuales. Las fichas manuales tienen prioridad."""
    if factory is None:
        import yfinance as yf
        factory = yf.Ticker
    assets, provenance = {}, []
    for ticker in tickers:
        metadata = {"ticker": ticker, "fuente": "yahoo",
                    "consultado_utc": datetime.now(timezone.utc).isoformat()}
        fields = {}
        try:
            instrument = factory(ticker)
            info = instrument.get_info() or {}
            if not info:
                raise ValueError("Yahoo devolvió una ficha vacía.")
            income, balance, cashflow = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
            try:
                income = instrument.income_stmt
            except Exception as exc:
                metadata["error_resultados"] = str(exc)
            try:
                balance = instrument.balance_sheet
            except Exception as exc:
                metadata["error_balance"] = str(exc)
            try:
                cashflow = instrument.cashflow
            except Exception as exc:
                metadata["error_flujos"] = str(exc)
            fields, details = extract_yahoo(info, income, balance, cashflow)
            metadata.update(details)
        except Exception as exc:
            metadata["error"] = str(exc)
        if ticker in overrides:
            fields.update(overrides[ticker])
            metadata["ajustes_manuales"] = ", ".join(sorted(overrides[ticker]))
        if fields:
            assets[ticker] = fields
        provenance.append(metadata)
    return assets, pd.DataFrame(provenance)
