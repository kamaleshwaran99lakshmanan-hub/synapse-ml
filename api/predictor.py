"""Live scoring with the 180-day fin+market model."""
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from api import live_data
from features.fin_market import (MIN_PRICE_DAYS, fact_tables, financial_features, market_features,
                                  periodic_filings)
from scrapers.sec_scraper import PANIC_WORDS, SECScraper

log = logging.getLogger(__name__)
MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "v2_180d"
METADATA = json.loads((MODEL_DIR / "metadata.json").read_text())
BOOSTER = xgb.Booster()
BOOSTER.load_model(str(MODEL_DIR / "xgb_180d_fin_market.json"))

MAX_FILING_AGE_DAYS = 200
PRICE_LOOKBACK_DAYS = 800
# The frontend styles exactly these three strings.
LEGACY_RISK = {"Low": "Low Risk", "Moderate": "Medium Risk", "Elevated": "Medium Risk", "High": "High Risk"}
TRAINING_SIC = [(7370, 7379), (3674, 3674), (3570, 3579), (4812, 4899), (5961, 5961)]
LABELS = {
    "rev_yoy": "Revenue growth vs. a year ago",
    "rev_qoq": "Revenue growth vs. last quarter",
    "rev_yoy_decel": "Change in revenue growth rate",
    "op_margin": "Operating margin",
    "op_margin_yoy_delta": "Change in operating margin",
    "net_margin": "Net profit margin",
    "opex_to_revenue": "R&D and SG&A as a share of revenue",
    "opex_to_revenue_yoy_delta": "Change in R&D and SG&A share",
    "log_cash": "Cash scale",
    "ocf_to_assets": "Operating cash flow relative to assets",
    "cash_runway_q": "Cash runway (quarters)",
    "debt_to_cash": "Debt relative to cash",
    "log_assets": "Company scale (total assets)",
    "is_cash_burning": "Burning cash this quarter",
    "ret_63d": "3-month stock return",
    "ret_126d": "6-month stock return",
    "ret_252d": "12-month stock return",
    "excess_63d": "3-month return vs. Nasdaq-100",
    "excess_126d": "6-month return vs. Nasdaq-100",
    "max_drawdown_126d": "Largest 6-month price drop",
    "volatility_90d": "Recent price volatility",
}


# Signed percentages; levels (never read as a change); and differences between two percentages.
SIGNED_PERCENT = {"rev_yoy", "rev_qoq", "op_margin", "net_margin", "ret_63d", "ret_126d", "ret_252d",
                  "excess_63d", "excess_126d", "max_drawdown_126d", "ocf_to_assets"}
PLAIN_PERCENT = {"opex_to_revenue", "volatility_90d"}
POINTS = {"rev_yoy_decel", "op_margin_yoy_delta", "opex_to_revenue_yoy_delta"}


def dollars(amount):
    for size, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if amount >= size * 0.99995:
            return f"${amount / size:.1f}{suffix}"
    return f"${amount:.0f}"


def display_value(name, value):
    """Human-readable form of a model input. The model itself never sees this."""
    if pd.isna(value):
        return "not reported"
    if name in SIGNED_PERCENT:
        return f"{value * 100:+.1f}%"
    if name in PLAIN_PERCENT:
        return f"{value * 100:.1f}%"
    if name in POINTS:
        return f"{value * 100:+.1f} pts"
    if name == "debt_to_cash":
        return f"{value:.2f}x"
    if name in ("log_assets", "log_cash"):
        return dollars(np.expm1(value))  # inputs are log(1 + dollars)
    if name == "cash_runway_q":
        return "40+ quarters" if value >= 40 else f"{value:.1f} quarters"
    if name == "is_cash_burning":
        return "Yes" if value else "No"
    raise ValueError(f"No display format for {name}")


class PredictionError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class Resolver:
    """The original ticker/company-name matching, fed from the cached SEC list."""
    resolve_company_to_ticker = SECScraper.resolve_company_to_ticker
    _aliases = {"GOOGLE": "GOOGL", "ALPHABET": "GOOGL", "FACEBOOK": "META", "META": "META",
                "AMAZON": "AMZN", "APPLE": "AAPL", "MICROSOFT": "MSFT", "TESLA": "TSLA"}

    def __init__(self, raw):
        self._ticker_map, self._company_map = {}, {}
        for v in raw.values():
            ticker = v["ticker"].upper()
            self._ticker_map[ticker] = str(v["cik_str"]).zfill(10)
            self._company_map[v["title"].upper()] = ticker


def latest_periodic_filing(subs, cik):
    recent = ((subs or {}).get("filings") or {}).get("recent") or {}
    cols = ["form", "filingDate", "reportDate", "accessionNumber"]
    f = pd.DataFrame({c: pd.Series(recent.get(c) or [], dtype=object) for c in cols})
    if f.empty:
        return None
    f = periodic_filings(f.fillna("").assign(cik=cik))
    f = f[(f.reportDate != "") & (f.filingDate != "")]
    return None if f.empty else f.sort_values("filingDate").iloc[-1]


def build_features(cik, ticker, subs, today=None):
    """The model's inputs as of the latest 10-K/10-Q filing date."""
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.today().normalize()
    filing = latest_periodic_filing(subs, cik)
    if filing is None:
        raise PredictionError(422, "no_us_periodic_filings",
                              "No 10-K or 10-Q found. Private and most non-US companies are not supported.")
    filed, period_end = pd.Timestamp(filing.filingDate), pd.Timestamp(filing.reportDate)
    if (today - filed).days > MAX_FILING_AGE_DAYS:
        raise PredictionError(422, "stale_filing", f"Latest 10-K/10-Q is from {filed.date()}, too old to score.")

    start = str((filed - pd.Timedelta(days=PRICE_LOOKBACK_DAYS)).date())
    close = live_data.price_history(ticker, start)
    bench = live_data.price_history("QQQ", start)
    days = int((close.index <= filed).sum())
    if days < MIN_PRICE_DAYS:
        raise PredictionError(422, "insufficient_price_history",
                              f"Only {days} trading days before {filed.date()}; {MIN_PRICE_DAYS} are needed.")
    market = market_features(close, bench, filed)
    if not market or bench[bench.index <= filed].index.max() < close[close.index <= filed].index.max():
        raise PredictionError(503, "stale_price_data", "Price data does not reach the filing date.")
    market.pop("max_price_date")
    if any(pd.isna(v) for v in market.values()):
        raise PredictionError(503, "incomplete_price_data", "Market features could not be computed.")

    facts = live_data.company_facts(cik)
    financial = financial_features(fact_tables(facts), filed, period_end)
    if pd.isna(financial["log_assets"]) and pd.isna(financial["rev_yoy"]):
        raise PredictionError(422, "financials_unavailable",
                              "SEC has no usable US-GAAP figures for the latest filing yet.")
    values = {**financial, **market}
    row = pd.DataFrame([[values[c] for c in METADATA["features"]]], columns=METADATA["features"], dtype=float)
    return row, filing


def benchmark(probability):
    """Where this score sits among past out-of-sample scores."""
    b = METADATA["benchmark"]
    below = int(np.searchsorted(b["percentiles"], probability, side="right")) - 1
    return {
        "percentile": min(max(below, 0), 100),
        "relative_to_avg": round(probability / b["base_rate"], 1),
        "base_rate": b["base_rate"],
        "tier_cutoffs": b["tier_cutoffs"],
        "distribution_curve": b["distribution_curve"],
    }


def score(row):
    data = xgb.DMatrix(row)
    raw = float(BOOSTER.predict(data)[0])
    cal = METADATA["calibration"]
    if cal["method"] == "platt":
        p = np.clip(raw, 1e-6, 1 - 1e-6)
        raw = float(1 / (1 + np.exp(-(cal["a"] * np.log(p / (1 - p)) + cal["b"]))))
    tiers = METADATA["risk_tiers"]
    tier = tiers["labels"][int(np.searchsorted(tiers["cutoffs"], raw, side="right"))]
    contributions = BOOSTER.predict(data, pred_contribs=True)[0][:-1]
    drivers = []
    order = np.argsort(-np.abs(contributions))
    reported = [i for i in order if not pd.isna(row.iloc[0, i])]
    for i in (reported or order)[:5]:
        name = METADATA["features"][i]
        value = row.iloc[0, i]
        drivers.append({"feature": name, "label": LABELS[name],
                        "value": None if pd.isna(value) else round(float(value), 4),
                        "display_value": display_value(name, value),
                        "contribution": round(float(contributions[i]), 4),
                        "direction": "increases risk" if contributions[i] > 0 else "lowers risk"})
    return raw, tier, drivers


def dashboard_signals(cik, subs, warnings):
    """Context the dashboard displays. None of it feeds the model."""
    out = {"ceo_panic_words": 0, "panic_words": [], "panic_word_frequencies": {},
           "fed_interest_rate": 4.25, "nasdaq_trend": 0.10}
    try:
        recent = subs["filings"]["recent"]
        accession = next(a for f, a in zip(recent["form"], recent["accessionNumber"]) if f == "10-K")
        text = live_data.filing_text(cik, accession).lower()
        counts = {p.replace(r"\b", ""): len(re.findall(p, text)) for p in PANIC_WORDS}
        counts = {w: n for w, n in counts.items() if n}
        out.update(ceo_panic_words=sum(counts.values()), panic_words=list(counts), panic_word_frequencies=counts)
    except Exception as e:
        log.warning("Filing language unavailable: %s", e)
        warnings.append("Filing language counts are unavailable and shown as zero.")
    try:
        out["fed_interest_rate"] = round(live_data.fred_latest("FEDFUNDS"), 2)
    except Exception:
        warnings.append("Fed rate unavailable; a fixed fallback value is shown.")
    try:
        start = str((pd.Timestamp.today() - pd.Timedelta(days=365)).date())
        ndx = live_data.price_history("^NDX", start)
        out["nasdaq_trend"] = round(float(ndx.iloc[-1] / ndx.iloc[0] - 1), 2)
    except Exception:
        warnings.append("Nasdaq trend unavailable; a fixed fallback value is shown.")
    return out


def predict(text):
    try:
        resolver = Resolver(live_data.company_tickers())
        ticker = resolver.resolve_company_to_ticker(text) if text.strip() else None
        if ticker is None:
            raise PredictionError(404, "company_not_found", "Company or ticker not found.")
        cik = resolver._ticker_map[ticker]
        subs = live_data.submissions(cik)
        if not subs:
            raise PredictionError(404, "company_not_found", "SEC has no filing record for this company.")
        # Training priced each company with its primary SEC ticker, so do the same.
        primary = (subs.get("tickers") or [ticker])[0]
        row, filing = build_features(cik, primary, subs)
        probability, tier, drivers = score(row)
        warnings = []
        sic = int(subs.get("sic") or 0)
        if not any(lo <= sic <= hi for lo, hi in TRAINING_SIC):
            warnings.append("Outside the tech sectors the model was trained on; treat this score with caution.")
        missing = [c for c in row.columns if pd.isna(row[c].iloc[0])]
        if missing:
            warnings.append(f"Missing financial inputs: {', '.join(LABELS[c] for c in missing)}.")
        signals = dashboard_signals(cik, subs, warnings)
    except live_data.ConfigError as e:
        raise PredictionError(503, "server_not_configured", str(e))
    except live_data.UpstreamError as e:
        raise PredictionError(503, "upstream_unavailable", str(e))

    return {
        # Existing contract
        "ticker": ticker,
        "company_name": subs.get("name", ticker),
        "fiscal_year_analyzed": filing.reportDate[:4],
        "layoff_probability": round(probability, 4),
        "risk_assessment": LEGACY_RISK[tier],
        "intelligence_signals": signals,
        # New fields
        "probability_180d": round(probability, 4),
        "risk_tier": tier,
        "top_drivers": drivers,
        "as_of_filing_date": filing.filingDate,
        "model_version": METADATA["model_version"],
        "target_definition": METADATA["target_definition"],
        "warnings": warnings,
        "benchmark": benchmark(probability),
    }
