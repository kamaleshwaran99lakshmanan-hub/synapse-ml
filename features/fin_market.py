"""
Feature engineering shared by offline training and live inference.

Any change here changes both, so retrain and rerun tests/test_parity.py.
"""
import numpy as np
import pandas as pd

FIN = ["rev_yoy", "rev_qoq", "rev_yoy_decel", "op_margin", "op_margin_yoy_delta", "net_margin",
       "opex_to_revenue", "opex_to_revenue_yoy_delta", "log_cash", "ocf_to_assets",
       "cash_runway_q", "debt_to_cash", "log_assets", "is_cash_burning"]
MARKET = ["ret_63d", "ret_126d", "ret_252d", "excess_63d", "excess_126d",
          "max_drawdown_126d", "volatility_90d"]
FIN_MARKET = FIN + MARKET
MIN_PRICE_DAYS = 253
MAX_PRICE_GAP_DAYS = 7

FLOWS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet"],
    "op_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "rd": ["ResearchAndDevelopmentExpense"],
    "sga": ["SellingGeneralAndAdministrativeExpense"],
    "selling": ["SellingAndMarketingExpense"],
    "admin": ["GeneralAndAdministrativeExpense"],
    "ocf": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
}
INSTANTS = {
    "assets": ["Assets"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "debt_total": ["LongTermDebt"],
    "debt_noncurrent": ["LongTermDebtNoncurrent", "ConvertibleDebtNoncurrent",
                        "LongTermDebtAndCapitalLeaseObligations"],
    "debt_current": ["LongTermDebtCurrent", "ConvertibleDebtCurrent"],
}


# --------------------------------------------------------------- financials
def fact_table(facts, concepts):
    """All USD facts for the concepts; earlier concepts take priority."""
    gaap = ((facts or {}).get("facts") or {}).get("us-gaap") or {}
    rows = [(e.get("start"), e["end"], e["val"], e["filed"], rank)
            for rank, name in enumerate(concepts)
            for e in ((gaap.get(name) or {}).get("units") or {}).get("USD") or []
            if e.get("end") and e.get("filed") and e.get("val") is not None]
    t = pd.DataFrame(rows, columns=["start", "end", "val", "filed", "rank"])
    for c in ("start", "end", "filed"):
        t[c] = pd.to_datetime(t[c])
    return t


def known(table, asof):
    """Latest version of each period among facts filed on or before `asof`."""
    t = table[table.filed <= asof].sort_values(["rank", "filed"], ascending=[False, True])
    return t.drop_duplicates(["start", "end"], keep="last")


def quarterly_series(table):
    """period end -> single-quarter value, deriving from year-to-date totals."""
    out = {}
    for _, g in table.dropna(subset=["start"]).groupby("start"):
        g = g.sort_values("end")
        prev_end, prev_val = None, None
        for r in g.itertuples():
            if 70 <= (r.end - r.start).days <= 105:
                out[r.end] = r.val
            elif prev_end is not None and 70 <= (r.end - prev_end).days <= 105:
                out.setdefault(r.end, r.val - prev_val)
            prev_end, prev_val = r.end, r.val
    return pd.Series(out, dtype=float).sort_index()


def near(series, date, tolerance=25):
    if series.empty:
        return np.nan
    gap = np.abs((series.index - date).days)
    i = gap.argmin()
    return series.iloc[i] if gap[i] <= tolerance else np.nan


def ratio(a, b, low=-10.0, high=10.0):
    if pd.isna(a) or pd.isna(b) or b == 0:
        return np.nan
    return float(np.clip(a / b, low, high))


def growth(now, before):
    if pd.isna(now) or pd.isna(before) or before <= 0:
        return np.nan
    return float(np.clip(now / before - 1, -1, 10))


def financial_features(tables, filed, period_end):
    k = {name: known(t, filed) for name, t in tables.items()}
    q = {name: quarterly_series(k[name]) for name in FLOWS}

    def instant(name):
        t = k[name]
        return near(pd.Series(t.val.values, index=pd.DatetimeIndex(t.end), dtype=float)
                    .groupby(level=0).last(), period_end, 10)

    def at(name, quarters_back):
        return near(q[name], period_end - pd.Timedelta(days=round(91.31 * quarters_back)))

    def revenue_yoy(back):
        return growth(at("revenue", back), at("revenue", back + 4))

    def opex(back):
        sga = at("sga", back)
        if pd.isna(sga):
            sga = at("selling", back) + at("admin", back)
        parts = [at("rd", back), sga]
        return np.nan if all(pd.isna(p) for p in parts) else np.nansum(parts)

    rev, rev_year = at("revenue", 0), at("revenue", 4)
    cash, assets, ocf = instant("cash"), instant("assets"), at("ocf", 0)
    debt = instant("debt_total")
    if pd.isna(debt):
        parts = [instant("debt_noncurrent"), instant("debt_current")]
        debt = np.nan if all(pd.isna(p) for p in parts) else np.nansum(parts)

    op_margin = ratio(at("op_income", 0), rev)
    opex_rev = ratio(opex(0), rev)
    runway = np.nan
    if not pd.isna(ocf) and not pd.isna(cash):
        runway = min(cash / abs(ocf), 40.0) if ocf < 0 else 40.0
    return {
        "rev_yoy": revenue_yoy(0),
        "rev_qoq": growth(rev, at("revenue", 1)),
        "rev_yoy_decel": revenue_yoy(0) - revenue_yoy(1),
        "op_margin": op_margin,
        "op_margin_yoy_delta": op_margin - ratio(at("op_income", 4), rev_year),
        "net_margin": ratio(at("net_income", 0), rev),
        "opex_to_revenue": opex_rev,
        "opex_to_revenue_yoy_delta": opex_rev - ratio(opex(4), rev_year),
        "log_cash": np.log1p(max(cash, 0)) if not pd.isna(cash) else np.nan,
        "ocf_to_assets": ratio(ocf, assets),
        "cash_runway_q": runway,
        "debt_to_cash": ratio(debt, cash, 0, 100),
        "log_assets": np.log1p(max(assets, 0)) if not pd.isna(assets) else np.nan,
        "is_cash_burning": np.nan if pd.isna(ocf) else float(ocf < 0),
    }


def fact_tables(facts):
    return {name: fact_table(facts, c) for name, c in {**FLOWS, **INSTANTS}.items()}


def periodic_filings(filings):
    """10-K/10-Q filings, one per (cik, filing date): the latest period reported that day."""
    p = filings[filings.form.isin(["10-K", "10-Q"])]
    return p.sort_values("reportDate").drop_duplicates(["cik", "filingDate"], keep="last")


# --------------------------------------------------------------- market
def market_features(close, bench, filed):
    c = close[close.index <= filed]
    # Require a full year of history ending within a week of the filing.
    if len(c) < MIN_PRICE_DAYS or (filed - c.index[-1]).days > MAX_PRICE_GAP_DAYS:
        return {}
    b = bench[bench.index <= filed]

    def ret(s, n):
        return s.iloc[-1] / s.iloc[-n - 1] - 1

    half = c.iloc[-127:]
    return {
        "ret_63d": ret(c, 63), "ret_126d": ret(c, 126), "ret_252d": ret(c, 252),
        "excess_63d": ret(c, 63) - ret(b, 63), "excess_126d": ret(c, 126) - ret(b, 126),
        "max_drawdown_126d": (half / half.cummax() - 1).min(),
        "volatility_90d": np.log(c.iloc[-64:]).diff().std() * np.sqrt(252),  # 63 trading days
        "max_price_date": c.index[-1],
    }
