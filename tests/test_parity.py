"""Live feature extraction must reproduce the offline parquet. Uses local caches only."""
import gzip
import json
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from api import live_data, predictor
from features.fin_market import FIN_MARKET

DATASET = Path("data/processed/expanded_quarterly_dataset.parquet")
FILINGS = Path("data/processed/universe_filings_v3.parquet")
TICKERS = ["MSFT", "AMZN", "META", "CRM", "SNAP", "INTC", "NET", "DDOG"]


def facts(cik):
    return json.loads(gzip.decompress(Path(f"data/cache/sec/companyfacts/CIK{cik}.gz").read_bytes()))


def prices(ticker, start):
    close = pd.read_parquet(f"data/cache/yfinance/{ticker}.parquet")["close"]
    return close[close.index >= start]


@unittest.skipUnless(DATASET.exists() and FILINGS.exists(), "offline dataset not present")
class ParityTest(unittest.TestCase):
    def test_live_features_match_training_rows(self):
        data, filings = pd.read_parquet(DATASET), pd.read_parquet(FILINGS)
        checked = 0
        for ticker in TICKERS:
            rows = data[(data.ticker == ticker) & data.priced].sort_values("filed_date")
            self.assertFalse(rows.empty, ticker)
            # Latest row plus an older one.
            for row in (rows.iloc[-1], rows.iloc[len(rows) // 2]):
                f = filings[(filings.cik == row.cik) & (filings.filingDate <= str(row.filed_date.date()))]
                f = f.sort_values("filingDate", ascending=False)
                subs = {"filings": {"recent": {c: f[c].tolist() for c in
                                               ["form", "filingDate", "reportDate", "accessionNumber"]}}}
                with mock.patch.object(live_data, "company_facts", facts), \
                        mock.patch.object(live_data, "price_history", prices):
                    live, filing = predictor.build_features(row.cik, ticker, subs, today=row.filed_date)
                self.assertEqual(filing.filingDate, str(row.filed_date.date()), ticker)
                self.assertEqual(list(live.columns), FIN_MARKET)
                np.testing.assert_allclose(live.iloc[0].to_numpy(float), row[FIN_MARKET].to_numpy(float),
                                           rtol=1e-9, atol=1e-12, equal_nan=True,
                                           err_msg=f"{ticker} {row.filed_date.date()}")
                checked += 1
        self.assertEqual(checked, 2 * len(TICKERS))


    def test_history_rows_match_training_rows(self):
        data, filings = pd.read_parquet(DATASET), pd.read_parquet(FILINGS)
        for ticker in TICKERS:
            rows = data[(data.ticker == ticker) & data.priced]
            cik = rows.cik.iloc[0]
            f = filings[filings.cik == cik]
            f = f[f.filingDate <= str(rows.filed_date.max().date())].sort_values("filingDate", ascending=False)
            subs = {"filings": {"recent": {c: f[c].tolist() for c in
                                           ["form", "filingDate", "reportDate", "accessionNumber"]}}}
            with mock.patch.object(live_data, "company_facts", facts), \
                    mock.patch.object(live_data, "price_history", prices):
                frame, used = predictor.build_history(cik, ticker, subs, today=rows.filed_date.max())
            self.assertGreaterEqual(len(used), 8, ticker)
            for i, filing in enumerate(used):
                expected = rows[rows.filed_date == pd.Timestamp(filing.filingDate)]
                self.assertEqual(len(expected), 1, f"{ticker} {filing.filingDate}")
                np.testing.assert_allclose(frame.iloc[i].to_numpy(float),
                                           expected[FIN_MARKET].iloc[0].to_numpy(float),
                                           rtol=1e-9, atol=1e-12, equal_nan=True,
                                           err_msg=f"{ticker} {filing.filingDate}")


class ModelContractTest(unittest.TestCase):
    def test_saved_feature_order_matches_code_and_model(self):
        self.assertEqual(predictor.METADATA["features"], FIN_MARKET)
        self.assertEqual(predictor.BOOSTER.feature_names, FIN_MARKET)
