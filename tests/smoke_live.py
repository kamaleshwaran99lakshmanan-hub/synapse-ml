"""Live smoke test (real SEC, Yahoo and FRED). Needs SEC_USER_AGENT.

Run: SEC_USER_AGENT="app you@example.com" python -m tests.smoke_live MSFT SNAP NET
"""
import sys

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)
for ticker in sys.argv[1:] or ["MSFT", "SNAP", "NET", "INTC", "ZZZZQ"]:
    r = client.post("/predict", json={"ticker": ticker})
    body = r.json()
    if r.status_code != 200:
        print(f"{ticker:6} HTTP {r.status_code} {body['detail']}")
        continue
    print(f"{ticker:6} p180={body['probability_180d']:.3f} {body['risk_tier']:8} "
          f"filed={body['as_of_filing_date']} warnings={body['warnings']}")
    b = body["benchmark"]
    print(f"         percentile={b['percentile']} relative_to_avg={b['relative_to_avg']}x")
    for h in body["history"]:
        print(f"         {h['quarter']} filed {h['filing_date']} p={h['probability_180d']:.3f} "
              f"{h['risk_tier']}{'  <- current' if h['is_current'] else ''}")
    for d in body["top_drivers"]:
        print(f"         {d['label']}: {d['display_value']} ({d['direction']})")
