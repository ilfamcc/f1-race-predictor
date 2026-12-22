"""Train the race-result model and evaluate it on seasons it never saw.

Run:  .venv/bin/python train.py

Split by time (never random: that would leak future form into the past):
  train  2014-2024   validate on 2025 (same regulations)
                     test on 2026     (new 2026 regulations: the hard case)
Compares the original base model with the current model against the
"finish = grid order" baseline, then refits on everything and saves:
  model.joblib       predicted finishing order
  race_model.joblib  win / podium / points / retirement probabilities (race_model.py)

History of what was tried (details in README / backtest.py):
  - LightGBM LambdaRank ranker: lost to this simpler regressor, dropped
  - practice pace (OpenF1): no gain, off by default (USE_PRACTICE)
  - circuit, sprint, recency features: small gains, kept (MODEL_FEATURES)
  - hyperparameters: tuned on 2018-2023 walk-forward (tune.py), tiny gain
"""
from pathlib import Path

import joblib
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

import features as F
from features import BASE_FEATURES, FEATURES, build_features

USE_PRACTICE = False
MODEL_FEATURES = (BASE_FEATURES + F.CIRCUIT_FEATURES + F.SPRINT_FEATURES + F.RECENCY_FEATURES
                  + (F.PRACTICE_FEATURES if USE_PRACTICE else []))
FEATURE_SETS = {"original model (base)": BASE_FEATURES, "current model": MODEL_FEATURES}


def _read(name):
    p = Path(f"data/{name}.csv")
    return pd.read_csv(p) if p.exists() else None


def load_data():
    return build_features(_read("results"), _read("qualifying"), _read("practice"), _read("sprint"))


# From tune.py (best of 25 on the 2018-2023 walk-forward). Previous defaults:
# learning_rate=0.05, max_iter=400, max_depth=4, min_samples_leaf=40, l2_regularization=1.0
DEFAULT_PARAMS = dict(learning_rate=0.03, max_iter=150, max_depth=4,
                      min_samples_leaf=80, l2_regularization=20.0)


def fit(df, features=MODEL_FEATURES, params=None):
    model = HistGradientBoostingRegressor(
        **{"loss": "absolute_error", "random_state": 0, **(params or DEFAULT_PARAMS)})
    return model.fit(df[features], df["position"])


def predicted_rank(model, df):
    """1 = predicted winner. Uses whichever features the model was trained on."""
    score = model.predict(df[list(model.feature_names_in_)])
    return df.assign(s=score).groupby("race_id")["s"].rank(method="first")


def grid_rank(df):
    return df.groupby("race_id")["grid"].rank(method="first")


def per_race(df, pred_rank):
    """One row of metrics per race."""
    out = {}
    for rid, g in df.assign(pr=pred_rank).groupby("race_id"):
        actual_top3 = set(g.nsmallest(3, "position")["driver"])
        pred_top3 = set(g.nsmallest(3, "pr")["driver"])
        out[rid] = {
            "winner": g.loc[g["pr"].idxmin(), "position"] == 1,
            "podium_hits": len(actual_top3 & pred_top3) / 3,
            "mae": (g["pr"] - g["position"]).abs().mean(),
            "spearman": spearmanr(g["pr"], g["position"])[0],
        }
    return pd.DataFrame(out).T.astype(float)


def evaluate(df, pred_rank):
    """Per-race metrics, averaged over races."""
    m = per_race(df, pred_rank).mean()
    return {"winner acc": f"{m.winner:.0%}", "podium overlap": f"{m.podium_hits:.0%}",
            "position MAE": f"{m.mae:.2f}", "spearman": f"{m.spearman:.3f}"}


def main():
    df = load_data()
    train = df[df.season <= 2024]
    models = {name: fit(train, feats) for name, feats in FEATURE_SETS.items()}

    rows = {}
    for name, test in [("2025 (validate)", df[df.season == 2025]),
                       ("2026 (test, new regs)", df[df.season == 2026])]:
        rows[(name, "baseline: grid order")] = evaluate(test, grid_rank(test))
        for k, m in models.items():
            rows[(name, k)] = evaluate(test, predicted_rank(m, test))
    print(pd.DataFrame(rows).T.to_string(), "\n")

    test = df[df.season.between(2025, 2026)]
    imp = permutation_importance(models["current model"], test[MODEL_FEATURES], test["position"],
                                 n_repeats=10, random_state=0, scoring="neg_mean_absolute_error")
    print("Feature importance (MAE increase when shuffled, 2025-2026):")
    print(pd.Series(imp.importances_mean, MODEL_FEATURES).sort_values(ascending=False).round(3).to_string())

    final = fit(df, MODEL_FEATURES)
    joblib.dump(final, "model.joblib")
    print(f"\nSaved model.joblib (trained on 2014-2026, {len(MODEL_FEATURES)} features, "
          f"practice={'on' if USE_PRACTICE else 'off'})")

    from race_model import RaceModel  # imported here: race_model imports this module
    joblib.dump(RaceModel().fit(df), "race_model.joblib")
    print("Saved race_model.joblib (retirement + finishing models for win/podium probabilities)")


if __name__ == "__main__":
    main()
