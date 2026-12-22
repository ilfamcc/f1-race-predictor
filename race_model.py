"""Probabilistic race model: retirement model + finishing-position model + race simulation.

  1. Retirement model (classifier): P(driver does not finish)
  2. Finishing model (regressor), trained only on drivers who finished:
     expected position IF they finish
  3. Monte Carlo: simulate the race N times. Each run, every driver retires with
     their probability; finishers are ordered by expected position + random race
     luck (Gaussian, std = SIGMA places). Counting outcomes gives P(win), P(podium),
     P(points) and expected position.

SIGMA (how much luck reshuffles the order) is fitted on 2018-2023 by prob_backtest.py.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

import features as F
from train import DEFAULT_PARAMS, MODEL_FEATURES

DNF_FEATURES = MODEL_FEATURES + F.RETIREMENT_FEATURES
DNF_PARAMS = dict(learning_rate=0.03, max_iter=150, max_depth=3,
                  min_samples_leaf=80, l2_regularization=20.0)
SIGMA = 1.5  # places; fitted on 2018-2023 by prob_backtest.py (win log loss)
N_SIMS = 10_000


class RaceModel:
    def __init__(self, sigma=SIGMA, finish_features=None, dnf_features=None):
        self.sigma = sigma
        self.finish_features = finish_features or MODEL_FEATURES
        self.dnf_features = dnf_features or DNF_FEATURES

    def fit(self, df):
        df = df[df["position"].notna()]
        self.dnf = HistGradientBoostingClassifier(random_state=0, **DNF_PARAMS).fit(
            df[self.dnf_features], df["dnf"].astype(int))
        fin = df[df["dnf"] == 0]
        self.finish = HistGradientBoostingRegressor(
            loss="absolute_error", random_state=0, **DEFAULT_PARAMS).fit(
            fin[self.finish_features], fin["position"])
        return self

    def components(self, df):
        """Per-driver p_dnf and expected position if finishing."""
        return pd.DataFrame({"p_dnf": self.dnf.predict_proba(df[self.dnf_features])[:, 1],
                             "mu": self.finish.predict(df[self.finish_features])}, index=df.index)

    def predict(self, df, sigma=None, n=N_SIMS, seed=0):
        """Win/podium/points probabilities for every row, simulated race by race."""
        comp = self.components(df)
        return simulate(df["race_id"], comp, self.sigma if sigma is None else sigma, n, seed)


def simulate(race_ids, comp, sigma, n=N_SIMS, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _, idx in race_ids.groupby(race_ids).groups.items():
        c = comp.loc[idx]
        k = len(c)
        dnf = rng.random((n, k)) < c["p_dnf"].to_numpy()
        score = c["mu"].to_numpy() + rng.normal(0, sigma, (n, k))
        score = np.where(dnf, 1e6 + rng.random((n, k)), score)  # retirements go to the back
        pos = score.argsort(axis=1).argsort(axis=1) + 1
        out.append(pd.DataFrame({
            "p_win": (pos == 1).mean(0), "p_podium": (pos <= 3).mean(0),
            "p_points": (pos <= 10).mean(0), "exp_pos": pos.mean(0),
            "p_dnf": c["p_dnf"].to_numpy(), "mu": c["mu"].to_numpy()}, index=idx))
    return pd.concat(out).loc[comp.index]
