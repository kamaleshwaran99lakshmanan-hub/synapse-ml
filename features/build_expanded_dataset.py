"""
Expanded, forward-looking dataset.

One row per company annual report. Label: a layoff in layoffs_seed.csv within
365 days AFTER the 10-K was filed. Panic-word counts are skipped (slow).

Run: python -m features.build_expanded_dataset
"""
import re
import time
import logging
import pandas as pd

from scrapers.sec_scraper import SECScraper
from scrapers.layoffs_fyi_scraper import NegativeSampleBuilder
from features.build_dataset import COMPANY_TO_TICKER, DatasetBuilder

OUTPUT_PATH = "data/processed/expanded_dataset.parquet"
HORIZON = pd.Timedelta(days=365)
SUFFIXES = {"inc", "corp", "corporation", "co", "ltd", "holdings", "holding",
            "group", "plc", "the", "technologies", "com", "de", "new", "class"}


def normalise(name):
    words = re.sub(r"[^a-z0-9 ]", " ", str(name).lower()).split()
    return " ".join(w for w in words if w not in SUFFIXES)


class FastScraper(SECScraper):
    """Same financials as SECScraper, without downloading filing text."""
    facts = None

    def _fetch_10k_accession_for_year(self, cik, target_year):
        return None

    def _fetch_company_facts(self, cik):
        self.facts = super()._fetch_company_facts(cik)
        return self.facts

    def filing_dates(self):
        """Period-end year -> date the 10-K for it was first filed."""
        entries = self.facts["facts"]["us-gaap"].get("Assets", {}).get("units", {}).get("USD", [])
        first = {}
        for e in entries:
            if e.get("form") == "10-K":
                key = e["end"]
                first[key] = min(e["filed"], first.get(key, e["filed"]))
        # Keep the latest period end in each calendar year (the fiscal year end).
        return {end[:4]: first[end] for end in sorted(first)}


def build():
    layoffs = pd.read_csv("data/raw/layoffs_seed.csv")
    layoffs["date"] = pd.to_datetime(layoffs["date"], errors="coerce")
    first_event, last_event = layoffs["date"].min(), layoffs["date"].max()

    scraper = FastScraper()
    by_title = {}
    for title, ticker in scraper._company_map.items():
        by_title.setdefault(normalise(title), ticker)
    manual = {k.lower(): v for k, v in COMPANY_TO_TICKER.items()}
    public = set(layoffs.loc[layoffs["stage"] == "Post-IPO", "company"].dropna())

    events, universe = {}, {}  # keyed by CIK so share classes merge
    for name, group in layoffs.groupby("company"):
        ticker = manual.get(name.strip().lower()) or (by_title.get(normalise(name)) if name in public else None)
        cik = scraper._resolve_cik(ticker) if ticker else None
        if cik:
            universe.setdefault(cik, ticker)
            events.setdefault(cik, []).extend(group["date"].dropna())
    for item in NegativeSampleBuilder().build_negative_samples():
        cik = scraper._resolve_cik(item["ticker"])
        if cik:
            universe.setdefault(cik, item["ticker"])  # labels still come from events

    rows, skipped = [], []
    for cik, ticker in universe.items():
        try:
            history = scraper.get_company_financials_historical(ticker)
            filed = scraper.filing_dates()
        except Exception as e:
            skipped.append((ticker, type(e).__name__))
            continue
        if not history or "error" in history[0]:
            skipped.append((ticker, "no data"))
            continue
        for row in history:
            if row["fiscal_year"] not in filed:
                continue
            date = pd.Timestamp(filed[row["fiscal_year"]])
            # Only keep rows whose whole 12-month window is covered by the label data.
            if date < first_event or date + HORIZON > last_event:
                continue
            row.pop("panic_words")
            row.pop("panic_word_frequencies")
            row.pop("panic_word_count")
            row["filing_date"] = date
            row["layoff_occurred"] = int(any(date < d <= date + HORIZON for d in events.get(cik, [])))
            rows.append(row)
        time.sleep(0.2)

    df = pd.DataFrame(rows)
    helper = DatasetBuilder.__new__(DatasetBuilder)
    df = helper._inject_market_contagion(helper._inject_macro_interest_rates(df))
    df.to_parquet(OUTPUT_PATH, index=False)

    logging.info("Companies tried %d, skipped %d: %s", len(universe), len(skipped), skipped)
    logging.info("Label data covers %s to %s", first_event.date(), last_event.date())
    logging.info("Saved %d rows, %d companies, %d positives", len(df), df.ticker.nunique(), df.layoff_occurred.sum())


if __name__ == "__main__":
    build()
