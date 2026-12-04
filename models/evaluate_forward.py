"""
Rolling expanding-window forward evaluation with embargo, in two tracks.

Track A: all rows (active + delisted), no price features.
Track B: only rows with complete price features.

Run (after offline.build_quarterly): python models/evaluate_forward.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from features.fin_market import FIN, MARKET

DATASET = Path("data/processed/expanded_quarterly_dataset.parquet")
RESULTS = Path("data/processed/forward_results.csv")

MACRO = ["ff_x_debt_to_cash", "ff_yoy_x_cash_burning", "curve_x_opex_to_revenue"]
PRIOR = ["had_prior_layoff_365d"]

TRACKS = {
    "A": {"financials": FIN, "fin+macro": FIN + MACRO, "fin+macro+prior": FIN + MACRO + PRIOR},
    "B": {"financials": FIN, "market": MARKET, "fin+market": FIN + MARKET,
          "fin+market+macro": FIN + MARKET + MACRO, "full+prior": FIN + MARKET + MACRO + PRIOR},
}


def splits(df, window):
    """Yield (test_year, train_mask, test_mask) among rows with known labels."""
    for year in (2023, 2024, 2025):
        start = pd.Timestamp(year=year, month=1, day=1)
        # The last 180-day split also takes whatever 2026 filings have finished windows.
        end_year = 2026 if (year == 2025 and window == 180) else year
        train = df.filed_date + pd.Timedelta(days=window) < start
        test = (df.filed_date >= start) & (df.filed_date.dt.year <= end_year)
        yield year, train, test


def models():
    yield "xgb", xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, min_child_weight=10,
                                   subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=42)
    yield "logit", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                 StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))


def lift(y, p, share):
    n = max(1, int(round(len(y) * share)))
    return y[np.argsort(-p, kind="stable")[:n]].mean() / y.mean()


def auc_interval(y, p, groups, n_boot=1000):
    """95% interval, resampling companies because their filings are correlated."""
    rng = np.random.default_rng(0)
    index = list(pd.Series(np.arange(len(y))).groupby(groups).indices.values())
    values = []
    for _ in range(n_boot):
        i = np.concatenate([index[j] for j in rng.integers(0, len(index), len(index))])
        if 0 < y[i].sum() < len(i):
            values.append(roc_auc_score(y[i], p[i]))
    return np.percentile(values, [2.5, 97.5])


def main():
    data = pd.read_parquet(DATASET)
    results = []
    for window in (365, 180):
        label = f"y_{window}d"
        for track, ablations in TRACKS.items():
            df = data.dropna(subset=[label])
            if track == "B":
                df = df[df.priced]
                assert df[MARKET].notna().all().all(), "Track B contains missing prices"
            df = df.reset_index(drop=True)
            for year, train, test in splits(df, window):
                assert not (df.filed_date[train] + pd.Timedelta(days=window) >= df.filed_date[test].min()).any(), \
                    "training label window overlaps test period"
                y_train, y = df.loc[train, label], df.loc[test, label].to_numpy()
                if y_train.nunique() < 2 or len(np.unique(y)) < 2:
                    print(f"skipped {window}d track {track} {year}: one class only")
                    continue
                for ablation, cols in ablations.items():
                    for model_name, model in models():
                        model.fit(df.loc[train, cols], y_train)
                        p = model.predict_proba(df.loc[test, cols])[:, 1]
                        low, high = auc_interval(y, p, df.cik[test].to_numpy())
                        results.append({
                            "window": window, "track": track, "test_year": year, "ablation": ablation,
                            "model": model_name, "train_n": int(train.sum()), "train_pos": int(y_train.sum()),
                            "n": len(y), "pos": int(y.sum()), "base_rate": y.mean(),
                            "roc_auc": roc_auc_score(y, p), "auc_low": low, "auc_high": high,
                            "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
                            "lift10": lift(y, p, 0.10), "lift20": lift(y, p, 0.20),
                        })

    r = pd.DataFrame(results)
    r.to_csv(RESULTS, index=False)
    pd.set_option("display.width", 250)
    print(r.round(3).to_string(index=False))
    explain(data, r)


def explain(data, r):
    """Top features of each track's best XGBoost ablation (chosen on test, so optimistic)."""
    for (window, track), g in r[r.model == "xgb"].groupby(["window", "track"]):
        means = g.groupby("ablation")[["roc_auc", "lift20"]].mean()
        best = means.roc_auc.idxmax()
        cols = TRACKS[track][best]
        label = f"y_{window}d"
        df = data.dropna(subset=[label])
        if track == "B":
            df = df[df.priced]
        *_, (year, train, test) = list(splits(df, window))
        model = dict(models())["xgb"].fit(df.loc[train, cols], df.loc[train, label])
        booster = model.get_booster()
        gain = pd.Series(booster.get_score(importance_type="total_gain")).reindex(cols).fillna(0)
        shap = booster.predict(xgb.DMatrix(df.loc[test, cols]), pred_contribs=True)[:, :-1]
        table = pd.DataFrame({"gain_share": gain / gain.sum(), "mean_abs_shap": np.abs(shap).mean(axis=0)},
                             index=cols).sort_values("gain_share", ascending=False).head(15)
        print(f"\n{window}d track {track}: best ablation '{best}' (latest split {year})")
        print(table.round(3).to_string())
        top = table.gain_share.iloc[0]
        if top > 0.35:
            print(f"WARNING: {table.index[0]} holds {top:.0%} of gain; check for leakage")
        row, every = means.loc[best], g[g.ablation == best]
        passed = row.roc_auc >= 0.70 and row.lift20 >= 2.0
        print(f"mean AUC {row.roc_auc:.3f} (worst split {every.roc_auc.min():.3f}), "
              f"mean top-20% lift {row.lift20:.2f}x -> {'CLEARS' if passed else 'DOES NOT CLEAR'} 0.70 / 2.0x")


if __name__ == "__main__":
    main()
