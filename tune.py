"""Hyperparameter search, scored by walk-forward position MAE.

Run:  .venv/bin/python tune.py

Tunes on 2018-2023 only, so 2024-2026 stays untouched for an honest check
(backtest.py). Prints the best settings: paste them into train.py's DEFAULT_PARAMS.
"""
import random

import pandas as pd

import features as F
from backtest import df, walk_forward
from train import DEFAULT_PARAMS, per_race

FEATS = F.BASE_FEATURES + F.CIRCUIT_FEATURES + F.SPRINT_FEATURES + F.RECENCY_FEATURES
START, END, N_TRIALS = 2018, 2023, 24
SPACE = {
    "loss": ["absolute_error", "squared_error"],
    "learning_rate": [0.02, 0.03, 0.05, 0.1],
    "max_iter": [150, 300, 500, 800],
    "max_depth": [2, 3, 4, 6, None],
    "min_samples_leaf": [20, 40, 80, 150],
    "l2_regularization": [0.0, 1.0, 5.0, 20.0],
}

random.seed(0)
trials = [dict(DEFAULT_PARAMS)] + [{k: random.choice(v) for k, v in SPACE.items()}
                                   for _ in range(N_TRIALS)]
test = df[df.season.between(START, END)]
results = []
for i, params in enumerate(trials):
    r = per_race(test, walk_forward(FEATS, START, END, params))
    results.append({**params, "mae": r.mae.mean(), "spearman": r.spearman.mean()})
    print(f"{i + 1:>2}/{len(trials)}  mae {r.mae.mean():.3f}  {params}")

res = pd.DataFrame(results).sort_values("mae")
print("\nTop 5 (row 0 = current defaults):")
print(res.head(5).to_string())
