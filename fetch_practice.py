"""Download free-practice laps from OpenF1 and turn them into per-driver pace features.

Run:  .venv/bin/python fetch_practice.py      (after fetch_data.py)

OpenF1 (https://openf1.org) is free and needs no account, but only has data from
2023 onward. Earlier races simply get no practice features (the model handles that).
Raw session data is cached in data/raw/openf1/, so re-runs only fetch what's new.
Writes data/practice.csv: one row per (season, round, car number).

Features, per driver per race weekend (all FP sessions that weekend):
  fp_best_gap_pct      one-lap pace: best lap of the weekend vs the fastest, %
  fp_longrun_gap_pct   race pace: median lap on long runs (4+ clean laps on one
                       set of tyres) vs the best driver ON THE SAME COMPOUND, %
                       (averaged over compounds and sessions)
  fp_longrun_rank      rank of the above within the race (1 = fastest)
  fp_laps              total practice laps; low mileage often means car trouble
"""
import datetime as dt
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

API = "https://api.openf1.org/v1"
RAW = Path(__file__).parent / "data" / "raw" / "openf1"
FIRST_YEAR = 2023
_last_call = [0.0]


def get(path, tries=6):
    """GET with throttling (OpenF1 free tier: ~30 requests/min) and back-off."""
    for i in range(tries):
        wait = 2.1 - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
        try:
            req = urllib.request.Request(f"{API}/{path}", headers={"User-Agent": "f1-predictor"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:  # OpenF1 answers 404 when a query has no rows
                return []
            print(f"  {e} - retrying")
        except Exception as e:
            print(f"  {e} - retrying")
        time.sleep(5 * 2 ** i)
    raise RuntimeError(f"failed: {path}")


def practice_sessions(year):
    cache = RAW / f"sessions_{year}.json"
    if cache.exists() and year < dt.date.today().year:
        return json.loads(cache.read_text())
    data = get(f"sessions?year={year}&session_type=Practice")
    cache.write_text(json.dumps(data))
    return data


def session_data(key):
    cache = RAW / f"session_{key}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    laps = get(f"laps?session_key={key}")
    stints = get(f"stints?session_key={key}")
    keep = ("driver_number", "lap_number", "lap_duration", "is_pit_out_lap")
    data = {"laps": [{k: l.get(k) for k in keep} for l in laps], "stints": stints}
    if laps:  # don't cache an empty answer: data may not be published yet
        cache.write_text(json.dumps(data))
    return data


MIN_RUN_LAPS = 4       # clean laps needed for a stint to count as a long run
MIN_DRIVERS_PER_TYRE = 3


def session_pace(data):
    """Per car number for one session: best lap, lap count, compound-adjusted long-run gap."""
    laps = pd.DataFrame(data["laps"])
    if laps.empty:
        return pd.DataFrame()
    laps = laps.dropna(subset=["lap_duration"])
    laps["is_pit_out_lap"] = laps["is_pit_out_lap"].fillna(False).astype(bool)
    out = pd.DataFrame({
        "best": laps[~laps.is_pit_out_lap].groupby("driver_number")["lap_duration"].min(),
        "n_laps": laps.groupby("driver_number")["lap_number"].count(),
    })

    stints = pd.DataFrame(data["stints"])
    if stints.empty:
        return out
    stints = stints.dropna(subset=["lap_start", "lap_end"])
    m = laps.merge(stints[["driver_number", "stint_number", "compound", "lap_start", "lap_end"]],
                   on="driver_number")
    m = m[(m.lap_number > m.lap_start) & (m.lap_number < m.lap_end)  # drop out- & in-laps
          & ~m.is_pit_out_lap]
    run = ["driver_number", "stint_number"]
    m = m[m.lap_duration <= m.groupby(run)["lap_duration"].transform("median") * 1.04]  # traffic
    m = m[m.groupby(run)["lap_duration"].transform("size") >= MIN_RUN_LAPS]
    if m.empty:
        return out
    # median long-run lap per driver per compound, compared only within the same compound
    pace = m.groupby(["compound", "driver_number"])["lap_duration"].median().reset_index()
    pace = pace[pace.groupby("compound")["driver_number"].transform("size") >= MIN_DRIVERS_PER_TYRE]
    pace["gap"] = (pace.lap_duration / pace.groupby("compound")["lap_duration"].transform("min") - 1) * 100
    out["longrun_gap"] = pace.groupby("driver_number")["gap"].mean()
    return out


def race_practice(season, rnd, race_date, sessions):
    """Practice features for one race weekend. `sessions` = that year's session list."""
    race_date = pd.Timestamp(race_date)
    keys = [s["session_key"] for s in sessions
            if not s.get("is_cancelled")
            and race_date - pd.Timedelta(days=4) <= pd.Timestamp(s["date_start"][:10]) <= race_date]
    per_session = [session_pace(session_data(k)) for k in keys]
    per_session = [p for p in per_session if not p.empty]
    if not per_session:
        return pd.DataFrame()
    allp = pd.concat(per_session).reset_index()
    g = allp.groupby("driver_number")
    best = g["best"].min()
    df = pd.DataFrame({
        "fp_best_gap_pct": ((best / best.min() - 1) * 100).clip(upper=5),
        "fp_longrun_gap_pct": g["longrun_gap"].mean().clip(upper=5) if "longrun_gap" in allp else np.nan,
        "fp_laps": g["n_laps"].sum(),
    })
    df["fp_longrun_rank"] = df["fp_longrun_gap_pct"].rank(method="min")
    df["fp_sessions"] = len(per_session)
    return df.rename_axis("number").reset_index().assign(season=season, round=rnd)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    races = (pd.read_csv("data/results.csv")[["season", "round", "date", "race"]]
             .drop_duplicates().query("season >= @FIRST_YEAR"))
    out = []
    for year, yr_races in races.groupby("season"):
        sessions = practice_sessions(year)
        for r in yr_races.itertuples():
            print(f"{year} R{r.round:>2} {r.race}")
            out.append(race_practice(year, r.round, r.date, sessions))
    df = pd.concat(out)
    df.to_csv("data/practice.csv", index=False)
    n_races = df[["season", "round"]].drop_duplicates().shape[0]
    print(f"-> data/practice.csv  {len(df)} rows, {n_races}/{len(races)} races with practice data")


if __name__ == "__main__":
    main()
