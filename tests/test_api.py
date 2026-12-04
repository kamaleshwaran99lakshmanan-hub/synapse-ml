"""API tests with SEC, Yahoo and FRED mocked. No network."""
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api import live_data, main, predictor

TODAY = pd.Timestamp.today().normalize()
FILED = TODAY - pd.Timedelta(days=30)
TICKERS = {"0": {"cik_str": 1, "ticker": "TEST", "title": "Test Software Inc"}}


def submissions(forms=("10-Q", "10-K"), filed=FILED):
    n = len(forms)
    return {"name": "Test Software Inc", "sic": "7372", "tickers": ["TEST"], "filings": {"recent": {
        "form": list(forms),
        "filingDate": [str((filed - pd.Timedelta(days=90 * i)).date()) for i in range(n)],
        "reportDate": [str((filed - pd.Timedelta(days=30 + 90 * i)).date()) for i in range(n)],
        "accessionNumber": [f"0000000001-26-00000{i}" for i in range(n)]}}}


def facts():
    end = FILED - pd.Timedelta(days=30)
    day = lambda d: str(d.date())
    quarters = [end - pd.Timedelta(days=round(91.31 * i)) for i in range(20)]
    flow = lambda v: {"units": {"USD": [{"start": day(q - pd.Timedelta(days=90)), "end": day(q),
                                         "val": v, "filed": day(q + pd.Timedelta(days=30))} for q in quarters]}}
    instant = lambda v: {"units": {"USD": [{"end": day(q), "val": v, "filed": day(q + pd.Timedelta(days=30))}
                                           for q in quarters]}}
    return {"facts": {"us-gaap": {
        "Revenues": flow(100), "OperatingIncomeLoss": flow(10), "NetIncomeLoss": flow(8),
        "NetCashProvidedByUsedInOperatingActivities": flow(12), "ResearchAndDevelopmentExpense": flow(20),
        "Assets": instant(1000), "CashAndCashEquivalentsAtCarryingValue": instant(200)}}}


def prices(days=1300):
    index = pd.bdate_range(end=FILED, periods=days)
    return pd.Series(np.linspace(50, 80, days), index=index, name="close")


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        self.mocks = {
            "company_tickers": lambda: TICKERS,
            "submissions": lambda cik: submissions(),
            "company_facts": lambda cik: facts(),
            "price_history": lambda ticker, start: prices(),
            "filing_text": lambda cik, acc: "restructuring and severance, more restructuring",
            "fred_latest": lambda series: 3.5,
        }

    def post(self, ticker="TEST", **overrides):
        with mock.patch.multiple(live_data, **{**self.mocks, **overrides}):
            return self.client.post("/predict", json={"ticker": ticker})

    def assert_error(self, response, status, code):
        self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(response.json()["detail"]["code"], code)

    def test_valid_ticker_keeps_old_contract_and_adds_fields(self):
        r = self.post("test")
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        for key in ["ticker", "company_name", "fiscal_year_analyzed", "layoff_probability",
                    "risk_assessment", "intelligence_signals", "probability_180d", "risk_tier",
                    "top_drivers", "as_of_filing_date", "model_version", "target_definition", "warnings"]:
            self.assertIn(key, body)
        self.assertEqual(set(body["intelligence_signals"]), {
            "ceo_panic_words", "panic_words", "panic_word_frequencies", "fed_interest_rate", "nasdaq_trend"})
        self.assertEqual(body["intelligence_signals"]["ceo_panic_words"], 3)
        self.assertIn(body["risk_assessment"], {"Low Risk", "Medium Risk", "High Risk"})
        self.assertIn(body["risk_tier"], {"Low", "Moderate", "Elevated", "High"})
        self.assertEqual(body["layoff_probability"], body["probability_180d"])
        self.assertTrue(0 <= body["probability_180d"] <= 1)
        self.assertEqual(len(body["top_drivers"]), 5)
        for d in body["top_drivers"]:
            self.assertIn(d["direction"], {"increases risk", "lowers risk"})
        self.assertEqual(body["as_of_filing_date"], str(FILED.date()))

    def test_driver_display_values(self):
        show = predictor.display_value
        self.assertEqual(show("rev_yoy", 0.498), "+49.8%")
        self.assertEqual(show("ret_252d", -0.319), "-31.9%")
        self.assertEqual(show("opex_to_revenue", 0.42), "42.0%")
        self.assertEqual(show("op_margin_yoy_delta", -0.031), "-3.1 pts")
        self.assertEqual(show("debt_to_cash", 3.417), "3.42x")
        self.assertEqual(show("log_assets", np.log1p(20.3e9)), "$20.3B")
        self.assertEqual(show("log_cash", np.log1p(0)), "$0")
        self.assertEqual(show("rev_qoq", float("nan")), "not reported")
        for name in predictor.METADATA["features"]:
            self.assertIsInstance(show(name, 1.0), str)
        for d in self.post().json()["top_drivers"]:
            self.assertTrue(d["display_value"])
            if d["feature"].startswith("log_"):
                self.assertTrue(d["display_value"].startswith("$"))

    def test_benchmark(self):
        body = self.post().json()
        b, saved = body["benchmark"], predictor.METADATA["benchmark"]
        self.assertEqual(set(b), {"percentile", "relative_to_avg", "base_rate", "tier_cutoffs",
                                  "distribution_curve"})
        self.assertIsInstance(b["percentile"], int)
        self.assertEqual(len(saved["percentiles"]), 101)
        self.assertEqual(saved["percentiles"], sorted(saved["percentiles"]))
        self.assertEqual(list(b["tier_cutoffs"]), ["Low", "Moderate", "Elevated", "High",
                                                   "low_max", "moderate_max", "elevated_max"])
        self.assertEqual(b["tier_cutoffs"]["low_max"], b["tier_cutoffs"]["Moderate"])
        self.assertEqual(list(b["tier_cutoffs"].values())[4:], predictor.METADATA["risk_tiers"]["cutoffs"])
        self.assertEqual(len(b["distribution_curve"]), 30)
        self.assertTrue(all(p["y"] >= 0 for p in b["distribution_curve"]))
        self.assertEqual(predictor.benchmark(0.0)["percentile"], 0)
        self.assertEqual(predictor.benchmark(1.0)["percentile"], 100)
        self.assertEqual(predictor.benchmark(saved["percentiles"][50])["percentile"], 50)
        self.assertEqual(predictor.benchmark(saved["base_rate"] * 2)["relative_to_avg"], 2.0)

    def test_unreported_features_are_not_drivers(self):
        names = predictor.METADATA["features"]
        row = pd.DataFrame([[np.nan] * 14 + [0.1] * 7], columns=names)
        drivers = predictor.score(row)[2]
        self.assertEqual(len(drivers), 5)
        self.assertTrue(all(d["value"] is not None for d in drivers))
        all_missing = pd.DataFrame([[np.nan] * len(names)], columns=names)
        self.assertEqual(len(predictor.score(all_missing)[2]), 5)

    def history_for(self, days_of_prices=1300, count=16):
        r = self.post(submissions=lambda cik: submissions(forms=("10-Q",) * count),
                      price_history=lambda t, s: prices(days_of_prices))
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def test_history(self):
        body = self.history_for()
        h = body["history"]
        self.assertEqual(len(h), 12)
        self.assertEqual([p["filing_date"] for p in h], sorted(p["filing_date"] for p in h))
        self.assertEqual([p["is_current"] for p in h], [False] * 11 + [True])
        self.assertEqual(h[-1]["probability_180d"], body["probability_180d"])
        self.assertEqual(h[-1]["risk_tier"], body["risk_tier"])
        self.assertEqual(set(h[0]), {"filing_date", "quarter", "probability_180d", "risk_tier", "is_current"})

    def test_history_is_shorter_for_newer_companies(self):
        h = self.history_for(days_of_prices=400)["history"]
        self.assertTrue(1 <= len(h) < 5, len(h))
        self.assertTrue(h[-1]["is_current"])

    def test_history_has_no_lookahead(self):
        full = self.history_for()["history"]
        cutoff = pd.Timestamp(full[5]["filing_date"])
        frames = []
        for changed in (False, True):
            def altered_prices(ticker, start):
                p = prices()
                if changed and ticker == "TEST":
                    p[p.index > cutoff] *= 0.2
                return p
            def altered_facts(cik):
                f = facts()
                if changed:
                    for concept in f["facts"]["us-gaap"].values():
                        for e in concept["units"]["USD"]:
                            if pd.Timestamp(e["filed"]) > cutoff:
                                e["val"] *= 7
                return f
            r = self.post(submissions=lambda cik: submissions(forms=("10-Q",) * 16),
                          price_history=altered_prices, company_facts=altered_facts)
            frames.append(r.json()["history"][:6])
        self.assertEqual(frames[0], frames[1])

    def test_calendar_quarter(self):
        self.assertEqual(predictor.calendar_quarter("2026-09-30"), "Q3 2026")
        self.assertEqual(predictor.calendar_quarter("2026-01-01"), "Q4 2025")

    def test_unknown_ticker(self):
        self.assert_error(self.post("ZZZZQ"), 404, "company_not_found")

    def test_blank_ticker(self):
        self.assert_error(self.post("   "), 404, "company_not_found")

    def test_missing_ticker_field(self):
        self.assertEqual(self.client.post("/predict", json={}).status_code, 422)

    def test_non_us_filer(self):
        r = self.post(submissions=lambda cik: submissions(forms=("20-F", "6-K")))
        self.assert_error(r, 422, "no_us_periodic_filings")

    def test_recent_ipo(self):
        r = self.post(price_history=lambda t, s: prices(120))
        self.assert_error(r, 422, "insufficient_price_history")

    def test_stale_filing(self):
        r = self.post(submissions=lambda cik: submissions(filed=TODAY - pd.Timedelta(days=400)))
        self.assert_error(r, 422, "stale_filing")

    def test_empty_company_facts(self):
        self.assert_error(self.post(company_facts=lambda cik: None), 422, "financials_unavailable")

    def test_yahoo_and_sec_outages(self):
        def down(*args):
            raise live_data.UpstreamError("down")
        for name in ("price_history", "company_facts", "submissions", "company_tickers"):
            with self.subTest(name):
                self.assert_error(self.post(**{name: down}), 503, "upstream_unavailable")

    def test_optional_signal_failure_still_predicts(self):
        def down(*args):
            raise RuntimeError("down")
        r = self.post(fred_latest=down, filing_text=down)
        self.assertEqual(r.status_code, 200, r.text)
        warnings = " ".join(r.json()["warnings"])
        self.assertIn("Filing language", warnings)
        self.assertIn("Fed rate", warnings)
        self.assertIn("Debt relative to cash", warnings)  # the mock reports no debt
        self.assertNotIn("debt_to_cash", warnings)

    def test_missing_user_agent_is_reported_not_500(self):
        with mock.patch.dict("os.environ", {}, clear=True), \
                mock.patch.object(live_data, "CACHE", live_data.Path("/nonexistent-cache")):
            r = self.client.post("/predict", json={"ticker": "TEST"})
        self.assert_error(r, 503, "server_not_configured")

    def test_search_keeps_response_shape(self):
        with mock.patch.multiple(live_data, **self.mocks):
            r = self.client.get("/search/test")
        self.assertEqual(r.json(), [{"ticker": "0000000001", "name": "TEST"}])

    def test_root(self):
        self.assertEqual(self.client.get("/").json(), {"status": "alive"})
