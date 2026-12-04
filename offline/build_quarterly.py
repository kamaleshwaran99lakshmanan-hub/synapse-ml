"""
Quarterly dataset: one row per (cik, filed_date) 10-K/10-Q since 2020.

Every input is restricted to what was available on or before filed_date.
Run (after offline.universe_v3): python -m offline.build_quarterly
"""
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from features.fin_market import (MARKET, fact_tables, financial_features, market_features,
                                  periodic_filings)
from offline.sec_client import get_json

OUT = Path("data/processed")
DATASET = OUT / "expanded_quarterly_dataset.parquet"
CACHE = Path("data/cache")
WINDOWS = (180, 365)

# --------------------------------------------------------------- rows
def company_rows(cik, filings):
    facts = get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json", f"companyfacts/CIK{cik}")
    if not facts:
        return []
    tables = fact_tables(facts)
    rows = []
    for f in filings.itertuples():
        filed, end = pd.Timestamp(f.filingDate), pd.Timestamp(f.reportDate or None)
        if pd.isna(end):
            continue
        features = financial_features(tables, filed, end)
        if pd.isna(features["log_assets"]) and pd.isna(features["rev_yoy"]):
            continue
        used = [t.filed[t.filed <= filed].max() for t in tables.values()]
        rows.append({"cik": cik, "filed_date": filed, "form": f.form,
                     "max_fact_filed": max((d for d in used if not pd.isna(d)), default=pd.NaT),
                     **features})
    return rows


# --------------------------------------------------------------- labels
def add_labels(df, events, cutoff):
    by_cik = {c: np.sort(g.date.values) for c, g in events.groupby("cik")}
    day = np.timedelta64(1, "D")
    empty = np.array([], dtype="datetime64[ns]")
    for window in WINDOWS:
        y = []
        for r in df.itertuples():
            e, t = by_cik.get(r.cik, empty), np.datetime64(r.filed_date)
            if r.filed_date + pd.Timedelta(days=window) > cutoff:
                y.append(np.nan)  # window not finished: unknown, never "no"
            else:
                y.append(float(((e > t) & (e <= t + window * day)).any()))
        df[f"y_{window}d"] = y
    df["had_prior_layoff_365d"] = [
        float(((by_cik.get(r.cik, empty) < np.datetime64(r.filed_date)) &
               (by_cik.get(r.cik, empty) >= np.datetime64(r.filed_date) - 365 * day)).any())
        for r in df.itertuples()]
    return df


# --------------------------------------------------------------- market
def price_history(ticker):
    path = CACHE / "yfinance" / f"{ticker}.parquet"
    if path.exists():
        return pd.read_parquet(path)["close"]
    import yfinance as yf
    h = yf.Ticker(ticker.replace(".", "-")).history(start="2018-01-01", auto_adjust=True)
    if h.empty:  # not cached, so a temporary outage is retried next run
        return pd.Series(dtype=float, name="close")
    close = h["Close"].rename("close").dropna()
    close.index = close.index.tz_localize(None).normalize()
    path.parent.mkdir(parents=True, exist_ok=True)
    close.to_frame().to_parquet(path)
    return close


# --------------------------------------------------------------- macro
def fred(series):
    path = CACHE / "fred" / f"{series}.csv"
    if not path.exists():
        r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}", timeout=60)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(r.text)
    d = pd.read_csv(io.StringIO(path.read_text()))
    s = pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(d.iloc[:, 0]))
    return s.dropna().sort_index()


def add_macro(df):
    rate, curve = fred("DFF"), fred("T10Y2Y")

    def before(s, date):  # strictly earlier: daily values publish the next day
        s = s[s.index < date]
        return (s.iloc[-1], s.index[-1]) if len(s) else (np.nan, pd.NaT)

    rows = []
    for d in df.filed_date:
        now, now_date = before(rate, d)
        year_ago, _ = before(rate, d - pd.Timedelta(days=365))
        slope, slope_date = before(curve, d)
        rows.append((now, now - year_ago, slope, max(now_date, slope_date)))
    m = pd.DataFrame(rows, columns=["ff", "ff_yoy", "curve", "max_macro_date"], index=df.index)
    df["max_macro_date"] = m.max_macro_date
    df["ff_x_debt_to_cash"] = m.ff * df.debt_to_cash
    df["ff_yoy_x_cash_burning"] = m.ff_yoy * df.is_cash_burning
    df["curve_x_opex_to_revenue"] = m.curve * df.opex_to_revenue
    return df


# --------------------------------------------------------------- build
def main():
    universe = pd.read_csv(OUT / "universe_v3.csv", dtype={"cik": str})
    filings = pd.read_parquet(OUT / "universe_filings_v3.parquet")
    cutoff = pd.Timestamp(filings.filingDate.max())

    is_205 = filings["items"].fillna("").str.split(",").apply(lambda x: "2.05" in x)
    events = filings[(filings.form == "8-K") & is_205].copy()
    events["date"] = pd.to_datetime(events.filingDate)

    periodic = periodic_filings(filings[filings.filingDate >= "2020-01-01"])
    groups = list(periodic.groupby("cik"))
    rows, failed = [], []

    def work(item):
        try:
            return company_rows(*item)
        except Exception as e:
            failed.append((item[0], f"{type(e).__name__}: {e}"[:120]))
            return []

    with ThreadPoolExecutor(4) as pool:
        for i, result in enumerate(pool.map(work, groups), 1):
            rows.extend(result)
            if i % 100 == 0:
                print(f"companyfacts {i}/{len(groups)}, rows {len(rows)}, failed {len(failed)}", flush=True)
    print(f"companies failed: {len(failed)} {failed[:5]}")
    if len(failed) > 0.02 * len(groups):
        raise SystemExit("Too many companyfacts failures; rerun to retry.")

    if not rows:
        raise SystemExit("No usable companyfacts rows; check the cached responses.")
    df = pd.DataFrame(rows).merge(universe[["cik", "ticker", "status", "last_filing"]], on="cik")
    df = add_macro(add_labels(df, events, cutoff))

    bench = price_history("QQQ")
    if bench.empty:
        raise SystemExit("No QQQ prices; rerun later.")
    market = []
    for cik, g in df.groupby("cik"):
        ticker = g.ticker.iloc[0]
        # Only current SEC tickers: an old symbol may now belong to another company.
        close = price_history(ticker) if isinstance(ticker, str) else pd.Series(dtype=float)
        for i, filed in g.filed_date.items():
            market.append({"index": i, **(market_features(close, bench, filed) if len(close) else {})})
    m = pd.DataFrame(market).set_index("index").reindex(columns=MARKET + ["max_price_date"])
    df = df.join(m)
    df["priced"] = df[MARKET].notna().all(axis=1)

    for col in ("max_fact_filed", "max_price_date"):
        assert not (df[col] > df.filed_date).any(), f"leak: {col} after filed_date"
    assert not (df.max_macro_date >= df.filed_date).any(), "leak: macro date not before filed_date"
    df.to_parquet(DATASET, index=False)

    print(f"\nrows {len(df)}, companies {df.cik.nunique()}, label cutoff {cutoff.date()}")
    print("\nprice coverage (rows):")
    cover = df.groupby("status").priced.agg(["size", "sum"])
    cover["dropped_in_track_B"] = cover["size"] - cover["sum"]
    cover["coverage"] = (cover["sum"] / cover["size"]).round(3)
    print(cover.to_string())
    for window in WINDOWS:
        y = f"y_{window}d"
        exits = (df[y] == 0) & (pd.to_datetime(df.last_filing) < df.filed_date + pd.Timedelta(days=window))
        print(f"\n{y} by filing year (exit-censored negatives: {int(exits.sum())})")
        print(df.dropna(subset=[y]).groupby(df.filed_date.dt.year)[y].agg(["count", "sum", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
