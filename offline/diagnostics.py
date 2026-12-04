"""Size-confounding, calibration and macro-drop checks on the cached quarterly parquet.

Run: python -m offline.diagnostics
"""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from models.evaluate_forward import (DATASET, FIN, MACRO, MARKET, PRIOR, auc_interval,
                                     lift, models, splits)

SIZE = ["log_assets", "log_cash"]


def load(data, window, track):
    df = data.dropna(subset=[f"y_{window}d"])
    return (df[df.priced] if track == "B" else df).reset_index(drop=True)


def fit_predict(df, window, cols, train, test, seed=42):
    model = dict(models())["xgb"].set_params(random_state=seed)
    model.fit(df.loc[train, cols], df.loc[train, f"y_{window}d"])
    return model.predict_proba(df.loc[test, cols])[:, 1]


def score(tag, df, window, p, test):
    y = df.loc[test, f"y_{window}d"].to_numpy()
    low, high = auc_interval(y, p, df.cik[test].to_numpy())
    print(f"  {tag:38} n={len(y):5} pos={int(y.sum()):3} base={y.mean():.3f} "
          f"AUC={roc_auc_score(y, p):.3f} ({low:.3f}-{high:.3f}) lift20={lift(y, p, .2):.2f}")


def main():
    data = pd.read_parquet(DATASET)
    base = FIN + MARKET

    print("1. SIZE CHECK (Track B, 2025 split, xgb)")
    for window in (180, 365):
        df = load(data, window, "B")
        *_, (_, train, test) = list(splits(df, window))
        median = df.loc[train, "log_assets"].median()  # from training rows only
        large, small = df.log_assets > median, df.log_assets <= median
        no_size = [c for c in base if c not in SIZE]
        print(f" {window}d (size median from training = ${np.expm1(median) / 1e9:.2f}B total assets)")
        score("fin+market (reference)", df, window, fit_predict(df, window, base, train, test), test)
        score("(a) without log_assets, log_cash", df, window, fit_predict(df, window, no_size, train, test), test)
        score("size only (log_assets, log_cash)", df, window, fit_predict(df, window, SIZE, train, test), test)
        for name, mask in (("large", large), ("small", small)):
            t = test & mask
            score(f"(b) {name}: trained on all", df, window, fit_predict(df, window, base, train, t), t)
            score(f"(b) {name}: trained on {name}", df, window, fit_predict(df, window, base, train & mask, t), t)
            score(f"    {name}: trained on {name}, no size", df, window,
                  fit_predict(df, window, no_size, train & mask, t), t)

    print("\n2. CALIBRATION (Track B, 2025 split, xgb; quintile 5 = highest risk)")
    for window, name, cols in ((180, "fin+market", base), (365, "full+prior", base + MACRO + PRIOR)):
        df = load(data, window, "B")
        *_, (_, train, test) = list(splits(df, window))
        p = fit_predict(df, window, cols, train, test)
        y = df.loc[test, f"y_{window}d"].to_numpy()
        q = pd.qcut(pd.Series(p).rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
        t = pd.DataFrame({"q": q, "p": p, "y": y}).groupby("q", observed=True).agg(
            n=("y", "size"), events=("y", "sum"), min_p=("p", "min"), max_p=("p", "max"),
            predicted=("p", "mean"), observed=("y", "mean"))
        print(f" {window}d {name}: mean predicted {p.mean():.3f}, observed {y.mean():.3f}, "
              f"train base {df.loc[train, f'y_{window}d'].mean():.3f}, Brier {brier_score_loss(y, p):.4f}, "
              f"Brier of constant observed rate {y.mean() * (1 - y.mean()):.4f}")
        print(t.round(3).to_string())

    print("\n3. MACRO DROP (xgb, mean of 5 seeds; delta = with macro minus without)")
    rows = []
    for window in (180, 365):
        for track, name, cols in (("A", "fin", FIN), ("A", "fin+prior", FIN + PRIOR),
                                  ("B", "fin+market", base), ("B", "full+prior", base + PRIOR)):
            df = load(data, window, track)
            for year, train, test in splits(df, window):
                y = df.loc[test, f"y_{window}d"].to_numpy()
                row = {"window": window, "track": track, "set": name, "year": year}
                for tag, c in (("without", cols), ("with", cols + MACRO)):
                    ps = [fit_predict(df, window, c, train, test, seed) for seed in range(5)]
                    row[f"auc_{tag}"] = np.mean([roc_auc_score(y, p) for p in ps])
                    row[f"lift_{tag}"] = np.mean([lift(y, p, .2) for p in ps])
                    row[f"seed_sd_{tag}"] = np.std([roc_auc_score(y, p) for p in ps])
                rows.append(row)
    r = pd.DataFrame(rows)
    r["auc_delta"] = r.auc_with - r.auc_without
    print(r.round(3).to_string(index=False))
    s = r.groupby(["window", "track", "set"])[["auc_without", "auc_with", "lift_without", "lift_with"]].agg(["mean", "min"])
    print("\n mean and worst split:")
    print(s.round(3).T.to_string())


if __name__ == "__main__":
    main()
