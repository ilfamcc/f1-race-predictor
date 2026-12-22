"""Walk-forward backtest: for each season Y, train on all seasons before Y, predict Y.

Run:  .venv/bin/python backtest.py

This is the most honest estimate of real-world accuracy: every race is predicted
by a model that only knew the past, just as it would in real use.

Each feature group is added to the base model on its own, then all together,
and compared race by race with the base model. "dMAE vs base" is the average
change in position error per race (negative = better) with a 95% interval: if the
interval includes 0, the difference could be noise.
"""
import numpy as np
import pandas as pd

import features as F
from train import fit, grid_rank, load_data, per_race, predicted_rank

df = load_data()


def walk_forward(feats, start, end, params=None):
    return pd.concat(predicted_rank(fit(df[df.season < y], feats, params), df[df.season == y])
                     for y in range(start, end + 1))


def compare(feature_sets, start, end, params=None):
    test = df[df.season.between(start, end)]
    runs = {"baseline: grid order": per_race(test, grid_rank(test))}
    for name, feats in feature_sets.items():
        print(f"  running {name}...", " " * 30, end="\r")
        runs[name] = per_race(test, walk_forward(feats, start, end, params))
    base = runs["base"]
    rows = {}
    for name, r in runs.items():
        d = r["mae"] - base["mae"]
        ci = 1.96 * d.std() / np.sqrt(len(d))
        rows[name] = {"winner acc": f"{r.winner.mean():.0%}", "podium overlap": f"{r.podium_hits.mean():.0%}",
                      "position MAE": f"{r.mae.mean():.3f}", "spearman": f"{r.spearman.mean():.3f}",
                      "dMAE vs base": "-" if name == "base" else f"{d.mean():+.3f} ± {ci:.3f}"}
    print(f"{len(base)} races, {start}-{end}, walk-forward", " " * 40)
    print(pd.DataFrame(rows).T.to_string(), "\n")


if __name__ == "__main__":
    B = F.BASE_FEATURES
    compare({
        "base": B,
        "+ circuit": B + F.CIRCUIT_FEATURES,
        "+ sprint": B + F.SPRINT_FEATURES,
        "+ recency": B + F.RECENCY_FEATURES,
        "+ circuit + sprint + recency": B + F.CIRCUIT_FEATURES + F.SPRINT_FEATURES + F.RECENCY_FEATURES,
    }, 2018, 2026)
