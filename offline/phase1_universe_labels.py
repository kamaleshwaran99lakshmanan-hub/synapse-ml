"""
Phase 1: tech universe from SIC codes, 8-K Item 2.05 events, and label audit.

Run: python -m offline.phase1_universe_labels
"""
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from offline.sec_client import get_json

OUT = Path("data/processed")
SEED_PATH = Path("data/raw/layoffs_seed.csv")
CROSSWALK_PATH = Path("data/mappings/seed_cik_crosswalk.csv")
START = "2020-01-01"
SIC_RANGES = [(7370, 7379), (3674, 3674), (3570, 3579), (4812, 4899), (5961, 5961)]
US_EXCHANGES = {"Nasdaq", "NYSE", "CBOE"}
# Hand-entered where the seed's brand name differs from the SEC registrant title.
MANUAL_TICKERS = {
    "google": "GOOGL", "meta": "META", "amazon": "AMZN", "zoom": "ZM", "unity": "U",
    "cisco": "CSCO", "robinhood": "HOOD", "snap": "SNAP", "salesforce": "CRM",
    "microsoft": "MSFT", "intel": "INTC", "dell": "DELL", "hp": "HPQ", "ibm": "IBM",
    "block": "XYZ", "instacart": "CART", "rivian": "RIVN", "electronic arts": "EA",
}
SUFFIXES = {"inc", "corp", "corporation", "co", "ltd", "holdings", "holding",
            "group", "plc", "the", "technologies", "com", "de", "new", "class"}


def normalise(name):
    words = re.sub(r"[^a-z0-9 ]", " ", str(name).lower()).split()
    return " ".join(w for w in words if w not in SUFFIXES)


def submissions(cik):
    return get_json(f"https://data.sec.gov/submissions/CIK{cik}.json", f"submissions/CIK{cik}")


def filings(cik, main):
    """All filings since START, including SEC's overflow pages."""
    pages = [main["filings"]["recent"]]
    for extra in main["filings"].get("files", []):
        if extra["filingTo"] >= START:
            pages.append(get_json(f"https://data.sec.gov/submissions/{extra['name']}",
                                  f"submissions/{extra['name'][:-5]}"))
    cols = ["form", "filingDate", "items", "accessionNumber"]
    df = pd.concat([pd.DataFrame({c: p[c] for c in cols}) for p in pages if p], ignore_index=True)
    return df[df.filingDate >= START].drop_duplicates("accessionNumber")


def build_universe():
    raw = get_json("https://www.sec.gov/files/company_tickers.json", "company_tickers")
    tickers = {}
    for row in raw.values():  # first ticker listed per CIK is kept as primary
        tickers.setdefault(str(row["cik_str"]).zfill(10), row["ticker"].upper())
    all_tickers = {row["ticker"].upper(): str(row["cik_str"]).zfill(10) for row in raw.values()}
    print(f"company_tickers.json: {len(tickers)} unique CIKs", flush=True)

    failed = []

    def screen(cik):
        try:
            main = submissions(cik)
            if not main:
                return None
            sic = int(main.get("sic") or 0)
            if not any(lo <= sic <= hi for lo, hi in SIC_RANGES):
                return None
            if not US_EXCHANGES & set(main.get("exchanges") or []):
                return None
            f = filings(cik, main)
            periodic = f[f.form.isin(["10-K", "10-Q"])]
            if periodic.empty:  # drops foreign 20-F filers and dormant shells
                return None
            return ({"cik": cik, "ticker": tickers[cik], "name": main["name"], "sic": sic,
                     "first_periodic": periodic.filingDate.min(), "last_periodic": periodic.filingDate.max()},
                    f.assign(cik=cik))
        except Exception as e:
            failed.append((cik, str(e)[:100]))
            return None

    results = []
    with ThreadPoolExecutor(8) as pool:
        for i, result in enumerate(pool.map(screen, tickers), 1):
            if result:
                results.append(result)
            if i % 1000 == 0:
                print(f"screened {i}, kept {len(results)}, failed {len(failed)}", flush=True)
    if len(failed) > 0.01 * len(tickers):
        raise RuntimeError(f"Too many failures ({len(failed)}): {failed[:3]}")
    print(f"screening failures: {len(failed)} {failed[:5]}")
    universe = pd.DataFrame([r[0] for r in results])
    all_filings = pd.concat([r[1] for r in results], ignore_index=True)
    return universe, all_filings, all_tickers


def seed_events(universe, all_tickers):
    """Map seed rows to universe CIKs by exact normalised title or hand entry (never fuzzy)."""
    seeds = [SEED_PATH] + sorted(Path("data/raw").glob("layoffs_updated*.csv"))
    seed = pd.concat([pd.read_csv(p) for p in seeds if p.exists()], ignore_index=True)
    seed["date"] = pd.to_datetime(seed["date"], errors="coerce")
    seed = seed.dropna(subset=["company", "date"]).drop_duplicates(["company", "date"])

    titles = {}
    for r in universe.itertuples():
        titles.setdefault(normalise(r.name), set()).add(r.cik)
    in_universe = set(universe.cik)
    rows = []
    for company, g in seed.groupby("company"):
        public = (g["stage"] == "Post-IPO").any()
        key = company.strip().lower()
        cik, method = None, ""
        if key in MANUAL_TICKERS:
            cik, method = all_tickers.get(MANUAL_TICKERS[key]), "manual"
        elif public and len(titles.get(normalise(company), ())) == 1:
            cik, method = next(iter(titles[normalise(company)])), "exact_title"
        if public or cik:
            rows.append({"company": company, "cik": cik if cik in in_universe else None,
                         "method": method if cik in in_universe else "unmatched_or_outside_universe"})
    crosswalk = pd.DataFrame(rows)
    CROSSWALK_PATH.parent.mkdir(parents=True, exist_ok=True)
    crosswalk.to_csv(CROSSWALK_PATH, index=False)
    events = seed.merge(crosswalk.dropna(subset=["cik"]), on="company")[["cik", "company", "date"]]
    return events, crosswalk, seed, [str(p) for p in seeds]


def overlap(a, b, before, after):
    """Share of events in `a` with a same-company event in `b` dated within [a-before, a+after] days."""
    by_cik = {c: list(g.date) for c, g in b.groupby("cik")}
    hit = [any(-before <= (d - r.date).days <= after for d in by_cik.get(r.cik, [])) for r in a.itertuples()]
    return sum(hit), len(hit)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    universe, all_filings, all_tickers = build_universe()
    k = all_filings[(all_filings.form == "8-K") &
                    all_filings["items"].fillna("").str.split(",").apply(lambda x: "2.05" in x)]
    k = k.assign(date=pd.to_datetime(k.filingDate))[["cik", "date", "accessionNumber"]]
    seed, crosswalk, raw_seed, sources = seed_events(universe, all_tickers)

    universe.to_csv(OUT / "universe_v2.csv", index=False)
    all_filings.to_parquet(OUT / "universe_filings_v2.parquet", index=False)
    pd.concat([k.assign(source="8k_2.05"), seed.assign(source="seed")]).to_parquet(
        OUT / "layoff_events_v2.parquet", index=False)

    print(f"\nUNIVERSE: {len(universe)} CIKs")
    sic_group = universe.sic.map(lambda s: "software/IT 737x" if 7370 <= s <= 7379 else
                                 "semis 3674" if s == 3674 else "computers 357x" if 3570 <= s <= 3579 else
                                 "retail 5961" if s == 5961 else "telecom/media 48xx")
    print(sic_group.value_counts().to_string())
    print(f"stopped filing before 2026: {(universe.last_periodic < '2026-01-01').sum()}")

    print(f"\nLABEL SOURCES: {sources}; seed dates {raw_seed.date.min().date()} to {raw_seed.date.max().date()}")
    periodic = all_filings[all_filings.form.isin(["10-K", "10-Q"])]
    both = pd.concat([k[["cik", "date"]], seed[["cik", "date"]]])
    table = []
    for year in range(2020, 2027):
        active = set(periodic[periodic.filingDate.str[:4] == str(year)].cik)
        row = {"year": year, "active_companies": len(active)}
        for name, ev in [("8k", k), ("seed", seed), ("combined", both)]:
            e = ev[(ev.date.dt.year == year) & ev.cik.isin(active)]
            row[f"{name}_events"] = len(e)
            row[f"{name}_companies"] = e.cik.nunique()
            row[f"{name}_base_rate"] = round(e.cik.nunique() / max(len(active), 1), 3)
        table.append(row)
    table = pd.DataFrame(table)
    table.to_csv(OUT / "phase1_label_audit.csv", index=False)
    print(table.T.to_string(header=False))

    print(f"\nCROSSWALK (public seed companies): {crosswalk.method.value_counts().to_dict()}")
    lo, hi = seed.date.min(), raw_seed.date.max()
    k_window = k[k.date.between(lo, hi) & k.cik.isin(seed.cik)]
    print(f"\nOVERLAP {lo.date()} to {hi.date()}, {seed.cik.nunique()} matched companies")
    for before, after in [(7, 7), (30, 30), (90, 90)]:
        h, n = overlap(seed, k, before, after)
        h2, n2 = overlap(k_window, seed, after, before)
        print(f"+/-{before}d: seed events with an 8-K 2.05 {h}/{n} ({h/n:.1%}); "
              f"8-K 2.05 events with a seed event {h2}/{n2} ({h2/max(n2,1):.1%})")
    s_cos, k_cos = set(seed.cik), set(k[k.date.between(lo, hi)].cik)
    print(f"company level: {len(s_cos & k_cos)}/{len(s_cos)} matched seed companies ever filed 2.05; "
          f"{len(k_cos - s_cos)} universe companies filed 2.05 with no matched seed row")


if __name__ == "__main__":
    main()
