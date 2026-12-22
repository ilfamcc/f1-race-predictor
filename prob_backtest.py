"""Walk-forward evaluation of the probabilistic race model (race_model.py).

Run:  .venv/bin/python prob_backtest.py

1. For each season 2018-2026, fit the retirement + finishing models on earlier seasons.
2. Fit SIGMA (race luck) on 2018-2023 by win log loss.
3. Score 2024-2026 (never used for any fitting choice) against a baseline that
   uses each grid slot's historical win / podium / points / retirement rates.

Metrics (lower is better unless noted):
  win log loss   -log(probability given to the actual winner), averaged over races
  Brier          mean squared error of the probabilities, over all drivers
  AUC            retirement model: chance a retiring driver is rated riskier than a finisher (higher better)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from race_model import RaceModel, simulate
from train import load_data, per_race, predicted_rank, fit

TUNE, TEST = (2018, 2023), (2024, 2026)
SIGMAS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]
N = 5000  # sims per race during evaluation

df = load_data()
df = df[df.position.notna()].copy()
df["win"], df["podium"], df["points10"] = (df.position == 1), (df.position <= 3), (df.position <= 10)


def walk_forward_components(start, end):
    parts = []
    for y in range(start, end + 1):
        print(f"  fitting models for {y}...", end="\r")
        parts.append(RaceModel().fit(df[df.season < y]).components(df[df.season == y]))
    return pd.concat(parts)


def grid_baseline(start, end):
    """Each grid slot's historical rates, learned only from earlier seasons."""
    parts = []
    for y in range(start, end + 1):
        hist, test = df[df.season < y], df[df.season == y]
        g = hist.assign(slot=hist.grid.clip(upper=20)).groupby("slot")
        rates = g[["win", "podium", "points10", "dnf"]].mean()
        p = rates.reindex(test.grid.clip(upper=20)).fillna(0).to_numpy()
        parts.append(pd.DataFrame(p, index=test.index, columns=["p_win", "p_podium", "p_points", "p_dnf"]))
    out = pd.concat(parts)
    out["p_win"] /= out.groupby(df.loc[out.index, "race_id"])["p_win"].transform("sum")
    return out


def score(p, rows):
    t = df.loc[p.index]
    winner_p = p.loc[t.win.astype(bool), "p_win"].clip(lower=1e-3)
    return {
        "win log loss": -np.log(winner_p).mean(),
        "win Brier": ((p.p_win - t.win) ** 2).mean(),
        "podium Brier": ((p.p_podium - t.podium) ** 2).mean(),
        "points Brier": ((p.p_points - t.points10) ** 2).mean(),
        "retire Brier": ((p.p_dnf - t.dnf) ** 2).mean(),
        "retire AUC": roc_auc_score(t.dnf, p.p_dnf),
        "top pick wins": f"{t.win[p.groupby(t.race_id).p_win.idxmax()].mean():.0%}",
    }


def calibration(p):
    t = df.loc[p.index]
    bins = pd.cut(p.p_win, [0, 0.02, 0.1, 0.25, 0.5, 0.75, 1], include_lowest=True)
    c = pd.DataFrame({"predicted": p.p_win, "actual": t.win}).groupby(bins, observed=True)
    return c.agg(drivers=("actual", "size"), avg_predicted=("predicted", "mean"),
                 actually_won=("actual", "mean"))


comp = walk_forward_components(TUNE[0], TEST[1])
base = grid_baseline(TUNE[0], TEST[1])
tune_idx = df.index[df.season.between(*TUNE) & df.index.isin(comp.index)]
test_idx = df.index[df.season.between(*TEST) & df.index.isin(comp.index)]

print("Fitting race luck (sigma) on 2018-2023:" + " " * 20)
fits = {}
for s in SIGMAS:
    p = simulate(df.loc[tune_idx, "race_id"], comp.loc[tune_idx], s, N)
    fits[s] = score(p, tune_idx)
    print(f"  sigma {s:>3}: win log loss {fits[s]['win log loss']:.3f}  podium Brier {fits[s]['podium Brier']:.4f}")
best = min(fits, key=lambda s: fits[s]["win log loss"])
print(f"-> sigma = {best} places\n")

ids = df.loc[test_idx, "race_id"]
p_model = simulate(ids, comp.loc[test_idx], best, N)
p_base = base.loc[test_idx]
print(f"Held-out test, {ids.nunique()} races 2024-2026:")
res = pd.DataFrame({"grid-slot history": score(p_base, test_idx), "race model": score(p_model, test_idx)}).T
for c in res.columns:
    if c != "top pick wins":
        res[c] = res[c].astype(float).round(4)
print(res.to_string(), "\n")

print("Calibration of win probabilities, 2024-2026 (avg_predicted should match actually_won):")
print(calibration(p_model).round(3).to_string(), "\n")

# finishing order: rank by expected position vs the point-prediction model
test = df.loc[test_idx]
order_sim = p_model.assign(race_id=ids).groupby("race_id").exp_pos.rank(method="first")
order_reg = pd.concat(predicted_rank(fit(df[df.season < y]), df[df.season == y])
                      for y in range(TEST[0], TEST[1] + 1))
for name, r in [("point model (current)", order_reg), ("race model (expected pos)", order_sim)]:
    m = per_race(test, r).mean()
    print(f"{name:27s} order MAE {m.mae:.3f}  spearman {m.spearman:.3f}  winner {m.winner:.0%}")
print(f"\nBest sigma: {best}")
