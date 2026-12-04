"""
Survivorship-corrected tech universe from SEC's bulk submissions.zip.

Included: tech SIC code, at least one 10-K/10-Q since 2020, and either a current
US exchange ("active") or a Form 25 delisting notice since 2020 ("delisted").
SIC codes and exchanges are the company's latest values, not historical ones.

Run (with SEC_USER_AGENT set): python -m offline.universe_v3
"""
import json
import zipfile
from pathlib import Path

import pandas as pd
import requests

from offline.phase1_universe_labels import SIC_RANGES, US_EXCHANGES
from offline.sec_client import CACHE_DIR, USER_AGENT

URL = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"
ZIP_PATH = CACHE_DIR / "submissions.zip"
OUT = Path("data/processed")
COLS = ["form", "filingDate", "reportDate", "items", "accessionNumber"]


def download():
    if ZIP_PATH.exists():
        return
    ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = ZIP_PATH.with_suffix(".part")
    with requests.get(URL, headers={"User-Agent": USER_AGENT}, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    tmp.replace(ZIP_PATH)


def filing_table(z, info):
    """Recent plus overflow filings; tolerates missing, null or empty arrays."""
    history = info.get("filings") or {}
    pages = [history.get("recent")]
    pages += [json.loads(z.read(f["name"])) for f in history.get("files") or []
              if (f.get("filingTo") or "9999") >= "2019-01-01"]
    frames = [pd.DataFrame({c: pd.Series(p.get(c) or [], dtype=object) for c in COLS})
              for p in pages if p]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main():
    download()
    companies, filings, excluded = [], [], 0
    with zipfile.ZipFile(ZIP_PATH) as z:
        for name in z.namelist():
            if not (name.startswith("CIK") and name.endswith(".json") and "-submissions-" not in name):
                continue
            info = json.loads(z.read(name))
            sic = int(info.get("sic") or 0)
            if not any(lo <= sic <= hi for lo, hi in SIC_RANGES):
                continue
            f = filing_table(z, info)
            if f.empty or "filingDate" not in f:
                continue
            f["filingDate"] = f["filingDate"].fillna("").astype(str)
            f = f[f["filingDate"] >= "2019-01-01"].drop_duplicates("accessionNumber")
            recent = f[f.filingDate >= "2020-01-01"]
            if not recent.form.isin(["10-K", "10-Q"]).any():
                continue
            active = bool(US_EXCHANGES & set(info.get("exchanges") or []))
            if not active and not recent.form.isin(["25", "25-NSE"]).any():
                excluded += 1
                continue
            cik = name[3:13]
            tickers = info.get("tickers") or []
            companies.append({"cik": cik, "name": info["name"], "sic": sic,
                              "status": "active" if active else "delisted",
                              "ticker": tickers[0] if tickers else None,
                              "last_filing": f.filingDate.max()})
            filings.append(f.assign(cik=cik))

    u = pd.DataFrame(companies)
    f = pd.concat(filings, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    u.to_csv(OUT / "universe_v3.csv", index=False)
    f.to_parquet(OUT / "universe_filings_v3.parquet", index=False)
    print(f"universe: {len(u)}  {u.status.value_counts().to_dict()}")
    print(f"excluded (no current US exchange and no Form 25): {excluded}")
    print("with a ticker:", u.groupby("status").ticker.count().to_dict())
    print("latest filing date in data:", f.filingDate.max())


if __name__ == "__main__":
    main()
