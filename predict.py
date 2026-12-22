"""Predict the finishing order of a race from its qualifying result.

Run:  .venv/bin/python predict.py 2027 1     # upcoming race: run after qualifying
      .venv/bin/python predict.py 2026 23    # past race: prediction vs what happened

For an upcoming race the qualifying order is pulled from the API and used as
the grid (grid penalties aren't known until race day, so adjust by hand if needed),
and that weekend's practice sessions are pulled from OpenF1.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import fetch_practice
from features import build_features
from race_model import N_SIMS
from fetch_data import API, flatten, get


class NoQualifying(Exception):
    pass


def _read(name):
    p = Path(f"data/{name}.csv")
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def load_inputs():
    """Data and saved models, as predict_race() needs them."""
    return {"results": _read("results"), "quali": _read("qualifying"),
            "practice": _read("practice"), "sprint": _read("sprint"),
            "model": joblib.load("model.joblib"), "race_model": joblib.load("race_model.joblib")}


def predict_race(season, rnd, results, quali, practice, sprint, model, race_model, log=print):
    """Returns (race table sorted by predicted order, is_past). For a past race the
    table has an `actual` column. Raises NoQualifying for a future race with no quali yet."""
    is_past = ((results.season == season) & (results["round"] == rnd)).any()
    if is_past:
        target = results[(results.season == season) & (results["round"] == rnd)].copy()
        actual = target.set_index("driver")["position"]
        target[["position", "points", "status", "laps"]] = np.nan  # hide the outcome
    else:
        races = get(f"{API}/{season}/{rnd}/qualifying.json")["MRData"]["RaceTable"]["Races"]
        if not races:
            raise NoQualifying(f"No qualifying for {season} round {rnd} yet. Run this after qualifying.")
        r = races[0]
        q = flatten([{**{k: r[k] for k in ("season", "round", "raceName", "date")},
                      "circuitId": r["Circuit"]["circuitId"], "rows": r["QualifyingResults"]}],
                    "qualifying")
        quali = pd.concat([quali, q])
        target = q.drop(columns=["quali_pos", "quali_best"]).assign(
            grid=q["quali_pos"], position=np.nan, points=np.nan, status=np.nan, laps=np.nan)
        sp = get(f"{API}/{season}/{rnd}/sprint.json")["MRData"]["RaceTable"]["Races"]
        if sp:
            log("Sprint weekend: using Saturday's sprint result")
            sprint = pd.concat([sprint, flatten([{**{k: sp[0][k] for k in ("season", "round", "raceName", "date")},
                                                  "circuitId": sp[0]["Circuit"]["circuitId"],
                                                  "rows": sp[0]["SprintResults"]}], "sprint")])
        if season >= fetch_practice.FIRST_YEAR:
            log("Fetching this weekend's practice sessions from OpenF1...")
            fetch_practice.RAW.mkdir(parents=True, exist_ok=True)
            fp = fetch_practice.race_practice(season, rnd, r["date"], fetch_practice.practice_sessions(season))
            if fp.empty:
                log("  no practice data found: predicting without practice pace")
            practice = pd.concat([practice, fp])

    # history up to (and including) the target race only
    history = results[(results.season < season) | ((results.season == season) & (results["round"] < rnd))]
    df = build_features(pd.concat([history, target]), quali, practice, sprint)
    race = df[(df.season == season) & (df["round"] == rnd)].copy()

    race["pred_score"] = model.predict(race[list(model.feature_names_in_)])
    probs = race_model.predict(race)
    race = race.join(probs[["p_win", "p_podium", "p_points", "p_dnf"]])
    race = race.sort_values("pred_score").reset_index(drop=True)
    race.index += 1
    if is_past:
        race["actual"] = race["driver"].map(actual).astype(int).values
    return race, is_past


def main():
    season, rnd = int(sys.argv[1]), int(sys.argv[2])
    try:
        race, is_past = predict_race(season, rnd, **load_inputs())
    except NoQualifying as e:
        sys.exit(str(e))

    print(f"\n{race.race.iloc[0]} {season}: predicted finishing order and chances "
          f"({N_SIMS:,} simulated races)\n")
    out = race[["driver_name", "team", "grid", "fp_longrun_rank",
                "p_win", "p_podium", "p_points", "p_dnf"] + (["actual"] if is_past else [])].rename(
        columns={"driver_name": "driver", "fp_longrun_rank": "FP pace", "p_win": "win",
                 "p_podium": "podium", "p_points": "points", "p_dnf": "retire"})
    out["FP pace"] = out["FP pace"].map(lambda x: "-" if pd.isna(x) else int(x))
    for c in ("win", "podium", "points", "retire"):
        out[c] = out[c].map(lambda x: "<1%" if 0 < x < 0.005 else f"{x:.0%}")
    print(out.to_string())
    if is_past:
        print("\nNote: the saved model was trained on all data through 2026, so a past race is "
              "in-sample.\nFor honest accuracy estimates see backtest.py and prob_backtest.py.")
    print("Order = most likely finishing order (model.joblib). Chances come from simulating the race\n"
          "(race_model.joblib), so a driver lower down can have a higher win chance. "
          "FP pace = practice long-run pace rank.")


if __name__ == "__main__":
    main()
