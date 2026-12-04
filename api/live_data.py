"""Cached, rate-limited live data for inference: SEC EDGAR, yfinance and FRED."""
import io
import json
import os
import re
import threading
import time
from pathlib import Path

import pandas as pd
import requests

CACHE = Path(os.environ.get("LIVE_CACHE_DIR", Path(__file__).resolve().parent.parent / "data/cache/live"))
TICKER_TTL = 24 * 3600
SHORT_TTL = 3600
DOCUMENT_TTL = 30 * 24 * 3600
MIN_INTERVAL = 1 / 7

_lock = threading.Lock()
_next_slot = 0.0


class UpstreamError(Exception):
    """SEC or Yahoo could not be reached, or refused the request."""


class ConfigError(Exception):
    pass


def _cached(name, ttl, fetch):
    """Return cached text younger than ttl, else fetch and store it. Stale data is never served."""
    path = CACHE / name
    if path.exists() and time.time() - path.stat().st_mtime < ttl:
        return path.read_text()
    text = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)
    return text


def _sec_get(url):
    global _next_slot
    agent = os.environ.get("SEC_USER_AGENT")
    if not agent:
        raise ConfigError("SEC_USER_AGENT is not set on the server.")
    for attempt in range(3):
        with _lock:
            slot = max(time.monotonic(), _next_slot)
            _next_slot = slot + MIN_INTERVAL
        time.sleep(max(0.0, slot - time.monotonic()))
        try:
            r = requests.get(url, headers={"User-Agent": agent}, timeout=20)
        except requests.RequestException as e:
            error = type(e).__name__
        else:
            if r.status_code == 200:
                return r.text
            if r.status_code == 404:
                return "null"
            error = f"HTTP {r.status_code}"
            if r.status_code == 403:
                break
        time.sleep(2 ** attempt)
    raise UpstreamError(f"SEC request failed ({error}).")


def _sec_json(url, name, ttl):
    return json.loads(_cached(name, ttl, lambda: _sec_get(url)))


def company_tickers():
    data = _sec_json("https://www.sec.gov/files/company_tickers.json", "company_tickers.json", TICKER_TTL)
    if not data:
        raise UpstreamError("SEC ticker list is unavailable.")
    return data


def submissions(cik):
    return _sec_json(f"https://data.sec.gov/submissions/CIK{cik}.json", f"submissions/{cik}.json", SHORT_TTL)


def company_facts(cik):
    return _sec_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json",
                     f"companyfacts/{cik}.json", SHORT_TTL)


def price_history(ticker, start):
    """Adjusted daily closes from `start`; empty if Yahoo has none."""
    if not re.fullmatch(r"[A-Z0-9.\-^]{1,12}", ticker):
        raise UpstreamError("Unsupported ticker symbol.")

    def fetch():
        import yfinance as yf
        try:
            h = yf.Ticker(ticker.replace(".", "-")).history(start=start, auto_adjust=True)
        except Exception as e:
            raise UpstreamError(f"Yahoo Finance request failed ({type(e).__name__}).")
        if h.empty:  # not cached, so an outage is retried next request
            raise UpstreamError(f"Yahoo Finance returned no prices for {ticker}.")
        close = h["Close"].dropna()
        close.index = close.index.tz_localize(None).normalize()
        return close.rename("close").rename_axis("date").to_csv()

    text = _cached(f"prices/{ticker}_{start}.csv", SHORT_TTL, fetch)
    return pd.read_csv(io.StringIO(text), index_col="date", parse_dates=True)["close"]


def filing_text(cik, accession):
    url = (f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
           f"{accession.replace('-', '')}/{accession}.txt")
    return _cached(f"filings/{accession}.txt", DOCUMENT_TTL, lambda: _sec_get(url)[:500000])


def fred_latest(series):
    def fetch():
        r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}", timeout=15)
        r.raise_for_status()
        return r.text

    d = pd.read_csv(io.StringIO(_cached(f"fred/{series}.csv", SHORT_TTL, fetch)))
    return float(pd.to_numeric(d.iloc[:, 1], errors="coerce").dropna().iloc[-1])
