"""Download F1 race results and qualifying from the Jolpica API (the Ergast successor).

Run:  python fetch_data.py            # 2014 to current year
      python fetch_data.py 2018 2026  # custom range

Writes data/results.csv, data/qualifying.csv and data/sprint.csv. Seasons already downloaded are
cached in data/raw/ so re-running only fetches what's missing (the current
season is always re-fetched so new races show up).
"""
import datetime as dt
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

API = "https://api.jolpi.ca/ergast/f1"
RAW = Path(__file__).parent / "data" / "raw"
OUT = Path(__file__).parent / "data"


_last_call = [0.0]


def get(url, tries=9):
    """GET JSON. Spaced >= 0.5 s apart; on errors (e.g. 429 rate limit) backs off
    up to ~8 minutes in total, enough to ride out the API's hourly limit."""
    for i in range(tries):
        time.sleep(max(0.0, 0.5 - (time.time() - _last_call[0])))
        _last_call[0] = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "f1-predictor"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except Exception as e:  # rate limit (429) or network blip: back off
            wait = min(2 ** i * 2, 120)
            print(f"  retry in {wait}s ({e})")
            time.sleep(wait)
    raise RuntimeError(f"failed: {url}")


def fetch_season(year, kind):
    """kind = 'results' or 'qualifying'. Returns list of races (paged API, 100 rows/page)."""
    cache = RAW / f"{year}_{kind}.json"
    if cache.exists() and year < dt.date.today().year:
        return json.loads(cache.read_text())
    races, offset = {}, 0
    while True:
        d = get(f"{API}/{year}/{kind}.json?limit=100&offset={offset}")["MRData"]
        for race in d["RaceTable"]["Races"]:
            key = race["round"]
            rows = (race.get("Results") or race.get("QualifyingResults")
                    or race.get("SprintResults") or [])
            if key in races:  # a race split across two pages
                races[key]["rows"].extend(rows)
            else:
                races[key] = {k: race[k] for k in ("season", "round", "raceName", "date")}
                races[key]["circuitId"] = race["Circuit"]["circuitId"]
                races[key]["rows"] = rows
        offset += 100
        if offset >= int(d["total"]):
            break
        time.sleep(0.4)  # stay under the API's 4 req/s burst limit
    out = list(races.values())
    cache.write_text(json.dumps(out))
    return out


def to_seconds(t):
    if not t:
        return None
    m, _, s = t.rpartition(":")
    try:
        return (int(m) * 60 if m else 0) + float(s)
    except ValueError:
        return None


def flatten(races, kind):
    rows = []
    for r in races:
        base = {"season": int(r["season"]), "round": int(r["round"]), "race": r["raceName"],
                "date": r["date"], "circuit": r["circuitId"]}
        for x in r["rows"]:
            row = dict(base, driver=x["Driver"]["driverId"], number=int(x["number"]),
                       driver_name=f'{x["Driver"]["givenName"]} {x["Driver"]["familyName"]}',
                       team=x["Constructor"]["constructorId"])
            if kind == "results":
                row.update(grid=int(x["grid"]), position=int(x["position"]),
                           points=float(x["points"]), status=x["status"],
                           laps=int(x["laps"]))
            elif kind == "sprint":
                row.update(sprint_grid=int(x["grid"]), sprint_pos=int(x["position"]),
                           sprint_status=x["status"])
            else:
                times = [to_seconds(x.get(q)) for q in ("Q1", "Q2", "Q3")]
                times = [t for t in times if t]
                row.update(quali_pos=int(x["position"]),
                           quali_best=min(times) if times else None)
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 2014
    end = int(sys.argv[2]) if len(sys.argv) > 2 else dt.date.today().year
    RAW.mkdir(parents=True, exist_ok=True)
    for kind in ("results", "qualifying", "sprint"):
        races = []
        for year in range(max(start, 2021) if kind == "sprint" else start, end + 1):  # sprints began 2021
            print(f"{kind} {year}")
            races += fetch_season(year, kind)
        df = flatten(races, kind)
        df.to_csv(OUT / f"{kind}.csv", index=False)
        print(f"-> data/{kind}.csv  {len(df)} rows, {df[['season','round']].drop_duplicates().shape[0]} races")


if __name__ == "__main__":
    main()
