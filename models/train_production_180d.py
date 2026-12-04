"""
Train and export the 180-day fin+market production model (Track B rows only).

Run: python models/train_production_180d.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import gaussian_kde
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from features.fin_market import FIN_MARKET
from models.evaluate_forward import DATASET, auc_interval, lift, models, splits

OUT = ROOT / "models" / "v2_180d"
LABEL = "y_180d"
VERSION = "v2_180d_fin_market"
TARGET = ("6-month risk of a material restructuring/layoff event reported via SEC Form 8-K Item 2.05")
TIERS = ["Low", "Moderate", "Elevated", "High"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def platt(p, y):
    m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p), y)
    return float(m.coef_[0][0]), float(m.intercept_[0])


def apply(p, a, b):
    return 1 / (1 + np.exp(-(a * logit(p)[:, 0] + b)))


def benchmark(p, y, cutoffs):
    """Reference distribution of out-of-sample predictions, for context in the API."""
    p = np.clip(p, 1e-6, 1.0)
    # Probabilities are heavily skewed: estimate density in log space, then convert back to p.
    kde = gaussian_kde(np.log(p))
    x = np.geomspace(p.min(), p.max(), 30)
    density = kde(np.log(x)) / x
    return {
        "basis": "pooled out-of-sample predictions, test years 2023-2025, priced companies",
        "n": len(p),
        "base_rate": float(np.mean(y)),
        "base_rate_definition": "observed 180-day event rate",
        "mean_predicted": float(np.mean(p)),
        "tier_cutoffs": dict(zip(TIERS, [0.0, *cutoffs])),  # inclusive lower bound of each tier
        "percentiles": [float(v) for v in np.quantile(p, np.linspace(0, 1, 101))],
        "distribution_curve": [{"x": round(float(a), 6), "y": round(float(b), 4)} for a, b in zip(x, density)],
    }


def main():
    df = pd.read_parquet(DATASET)
    df = df[df.priced].dropna(subset=[LABEL]).reset_index(drop=True)
    assert df[[c for c in FIN_MARKET if c.startswith(("ret_", "excess_"))]].notna().all().all()

    folds, metrics = [], []
    for year, train, test in splits(df, 180):
        model = dict(models())["xgb"].fit(df.loc[train, FIN_MARKET], df.loc[train, LABEL])
        p = model.predict_proba(df.loc[test, FIN_MARKET])[:, 1]
        y = df.loc[test, LABEL].to_numpy()
        low, high = auc_interval(y, p, df.cik[test].to_numpy())
        folds.append(pd.DataFrame({"year": year, "p": p, "y": y}))
        metrics.append({"test_year": year, "n": len(y), "positives": int(y.sum()),
                        "roc_auc": roc_auc_score(y, p), "roc_auc_ci95": [low, high],
                        "pr_auc": average_precision_score(y, p), "brier_raw": brier_score_loss(y, p),
                        "top20_lift": lift(y, p, 0.20)})
    oos = pd.concat(folds, ignore_index=True)

    # Honest calibration test: fit on the earlier splits, score the latest one.
    early, last = oos[oos.year < 2025], oos[oos.year == 2025]
    a, b = platt(early.p.to_numpy(), early.y)
    raw_brier = brier_score_loss(last.y, last.p)
    cal_brier = brier_score_loss(last.y, apply(last.p.to_numpy(), a, b))
    use_platt = bool(cal_brier <= raw_brier)
    a, b = platt(oos.p.to_numpy(), oos.y) if use_platt else (1.0, 0.0)

    oos["cal"] = apply(oos.p.to_numpy(), a, b)
    cutoffs = [float(v) for v in np.quantile(oos.cal, [0.4, 0.6, 0.8])]
    oos["tier"] = np.array(TIERS)[np.searchsorted(cutoffs, oos.cal, side="right")]
    rates = oos.groupby("tier").y.agg(["size", "sum", "mean"])

    final = dict(models())["xgb"].fit(df[FIN_MARKET], df[LABEL])
    OUT.mkdir(parents=True, exist_ok=True)
    final.save_model(OUT / "xgb_180d_fin_market.json")
    params = {k: v for k, v in dict(models())["xgb"].get_params().items()
              if k in ("n_estimators", "max_depth", "learning_rate", "min_child_weight",
                       "subsample", "colsample_bytree", "reg_lambda", "random_state")}
    metadata = {
        "model_version": VERSION, "target_definition": TARGET, "features": FIN_MARKET,
        "hyperparameters": params, "xgboost_version": xgb.__version__,
        "training": {"rows": len(df), "positives": int(df[LABEL].sum()), "companies": int(df.cik.nunique()),
                     "first_filed_date": str(df.filed_date.min().date()),
                     "last_filed_date": str(df.filed_date.max().date()),
                     "label_cutoff_date": str((df.filed_date.max() + pd.Timedelta(days=180)).date())},
        "validation_note": "Out-of-sample metrics come from expanding-window splits, not the final fit.",
        "validation": metrics,
        "calibration": {"method": "platt" if use_platt else "none", "a": a, "b": b,
                        "check_2025_brier_raw": raw_brier, "check_2025_brier_platt": cal_brier},
        "risk_tiers": {"labels": TIERS, "cutoffs": cutoffs,
                       "basis": "40th/60th/80th percentiles of pooled out-of-sample probabilities",
                       "observed_event_rate": {t: {"n": int(rates.loc[t, "size"]),
                                                   "events": int(rates.loc[t, "sum"]),
                                                   "rate": float(rates.loc[t, "mean"])} for t in TIERS}},
    }
    metadata["benchmark"] = benchmark(oos.cal.to_numpy(), oos.y.to_numpy(), cutoffs)
    # Label cutoff is the real data cutoff recorded by the build, not an estimate.
    filings = pd.read_parquet(ROOT / "data/processed/universe_filings_v3.parquet", columns=["filingDate"])
    metadata["training"]["label_cutoff_date"] = str(filings.filingDate.max())
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
