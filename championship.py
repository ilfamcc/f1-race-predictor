"""Championship odds: simulate the rest of a season with the race model.

Run:  .venv/bin/python championship.py 2026 12     # odds after round 12 of 2026
      .venv/bin/python championship.py 2027 5      # mid-2027, once the season is underway

How it works:
  1. Start from the official standings after round R (Jolpica API).
  2. Train a pre-weekend race model on everything up to round R. It can't use the
     grid, qualifying or practice for future races (they haven't happened), so it
     uses form features instead (recent results, recent qualifying, track history).
     For future races, form is frozen at what's known after round R.
  3. Simulate every remaining race (and sprint) N times with race-to-race luck
     (SIGMA) and a season-long luck term per team and driver (TAU), so a car
     that improves or falls back over the season is possible. Count the outcomes.

SIGMA and TAU are fitted by championship_backtest.py on 2018-2026.
"""
import datetime as dt
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import features as F
from features import build_features
from fetch_data import API, get
from race_model import RaceModel

RAW = Path(__file__).parent / "data" / "raw"
SEASON_SIGMA = 1.5  # race-to-race luck for the pre-weekend model (places), fitted
SEASON_TAU = 0.5    # season-long luck per team (places), fitted; drivers get TAU / 2 on top
N_SIMS = 10_000
EVOLVING_FORM = True  # update form after each simulated race (won the backtest, championship_backtest.py)

RACE_POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
SPRINT_POINTS = {2021: [3, 2, 1]}  # other seasons: 8-7-6-5-4-3-2-1
DNF_FEATURES = F.SEASON_FEATURES + F.RETIREMENT_FEATURES


# ---------- data from the API (cached) ----------



def _cached(name, url, refresh):
    """refresh=True: data can still change (current season), so re-fetch if the
    cached copy is more than 6 hours old."""
    path = RAW / name
    if path.exists() and (not refresh or time.time() - path.stat().st_mtime < 6 * 3600):
        return json.loads(path.read_text())
    data = get(url)["MRData"]
    path.write_text(json.dumps(data))
    return data


def schedule(season):
    """[{round, race, date, circuit, sprint}] for the whole season."""
    d = _cached(f"schedule_{season}.json", f"{API}/{season}.json?limit=100",
                refresh=season >= dt.date.today().year)
    return [{"round": int(r["round"]), "race": r["raceName"], "date": r["date"],
             "circuit": r["Circuit"]["circuitId"], "sprint": "Sprint" in r}
            for r in d["RaceTable"]["Races"]]


def standings(season, rnd=None, kind="driver"):
    """Official standings after round `rnd` (None = final). Returns {id: points}."""
    path = f"{season}/{rnd}" if rnd else f"{season}"
    final_of_current = rnd is None and season >= dt.date.today().year
    d = _cached(f"standings_{season}_{rnd or 'final'}_{kind}.json",
                f"{API}/{path}/{kind}Standings.json?limit=100", refresh=final_of_current)
    lists = d["StandingsTable"]["StandingsLists"]
    if not lists:
        return {}
    key = "DriverStandings" if kind == "driver" else "ConstructorStandings"
    sub = "Driver" if kind == "driver" else "Constructor"
    idk = "driverId" if kind == "driver" else "constructorId"
    return {x[sub][idk]: float(x["points"]) for x in lists[0][key]}


# ---------- model inputs ----------

def current_lineup(season_results, after_round, window=3):
    """Two drivers per team: the most regular starters over the last `window` rounds
    (ties go to the most recent), so a one-off stand-in doesn't replace a regular."""
    recent = season_results[season_results["round"].between(after_round - window + 1, after_round)]
    if after_round not in set(recent["round"]):
        return recent.iloc[0:0][["driver", "number", "driver_name", "team"]]
    cand = (recent.groupby(["team", "driver"])
                  .agg(starts=("round", "size"), last=("round", "max"))
                  .reset_index().sort_values(["starts", "last"], ascending=False))
    seats, taken, picked = {}, set(), []
    for c in cand.itertuples():
        if seats.get(c.team, 0) < 2 and c.driver not in taken:
            seats[c.team] = seats.get(c.team, 0) + 1
            taken.add(c.driver)
            picked.append((c.driver, c.team))
    info = recent.sort_values("round").drop_duplicates("driver", keep="last").set_index("driver")
    return pd.DataFrame([{"driver": d, "team": t, "number": info.loc[d, "number"],
                          "driver_name": info.loc[d, "driver_name"]} for d, t in picked])


def prepare(season, after_round, results, quali, sprint):
    """Training rows up to the cut-off, and feature rows for every remaining race."""
    remaining = [r for r in schedule(season) if r["round"] > after_round]
    past = (results.season < season) | ((results.season == season) & (results["round"] <= after_round))
    hist = results[past]
    lineup = current_lineup(hist[hist.season == season], after_round)
    if lineup.empty:
        sys.exit(f"No results for {season} round {after_round} in data/results.csv "
                 "(run fetch_data.py).")
    future = pd.DataFrame([dict(row, season=season, round=r["round"], race=r["race"],
                                date=r["date"], circuit=r["circuit"])
                           for r in remaining for row in lineup.to_dict("records")])
    for c in ("grid", "position", "points", "status", "laps"):
        future[c] = np.nan

    q_past = (quali.season < season) | ((quali.season == season) & (quali["round"] <= after_round))
    s_past = (sprint.season < season) | ((sprint.season == season) & (sprint["round"] <= after_round))
    df = build_features(pd.concat([hist, future]) if len(future) else hist,
                        quali[q_past], None, sprint[s_past])
    train = df[df.position.notna()]
    fut = df[df.position.isna()].sort_values("date").copy()
    # Form for future races = what's known after the cut-off (the first future race's
    # values); track-specific features are still looked up per circuit.
    frozen = [c for c in dict.fromkeys(F.SEASON_FEATURES + F.RETIREMENT_FEATURES)
              if c not in F.CIRCUIT_SPECIFIC]
    if len(fut):
        fut[frozen] = fut.groupby("driver")[frozen].transform("first")
    return train, fut, remaining, lineup


def fit_season_model(train):
    return RaceModel(sigma=SEASON_SIGMA, finish_features=F.SEASON_FEATURES,
                     dnf_features=DNF_FEATURES).fit(train)


# ---------- simulation ----------

def _points_table(points, k):
    t = np.zeros(k + 1)
    t[1:len(points) + 1] = points[:k]
    return t


class FrozenForm:
    """Every future race uses form as known at the cut-off (computed once)."""

    def __init__(self, fut, comp, drivers):
        f = fut.assign(mu=comp["mu"], p_dnf=comp["p_dnf"])
        self.by_round = {rnd: g.set_index("driver").loc[drivers] for rnd, g in f.groupby("round")}

    def predict(self, rnd):
        c = self.by_round[rnd]
        return c["mu"].to_numpy(), c["p_dnf"].to_numpy()

    def update(self, pos, dnf, race_points):
        pass


class EvolvingForm:
    """Each simulated season keeps its own running form. After every simulated race the
    results-based features are updated and the model re-run for the next race.
    Qualifying-based features (no qualifying is simulated) stay frozen."""
    DRIVER = ["drv_form5", "drv_dnf10", "drv_form_ewm", "season_pts_before", "champ_rank_before"]
    TEAM = ["team_form5", "team_dnf10", "team_form_ewm", "team_season_form"]

    def __init__(self, model, train, fut, lineup, season, n):
        self.model, self.n = model, n
        self.drivers = lineup["driver"].tolist()
        lines = [F.TEAM_LINEAGE.get(t, t) for t in lineup["team"]]
        self.team_ids = sorted(set(lines))
        k, T = len(self.drivers), len(self.team_ids)
        self.onehot = np.zeros((k, T))
        self.onehot[np.arange(k), [self.team_ids.index(t) for t in lines]] = 1
        self.alpha = 1 - 0.5 ** (1 / F.EWM_HALFLIFE)
        self.base = {rnd: g.set_index("driver").loc[self.drivers] for rnd, g in fut.groupby("round")}
        self.cols = list(dict.fromkeys(model.finish_features + model.dnf_features))

        hist = train.sort_values("date")
        def tile(a):
            return np.repeat(np.asarray(a, float)[None], n, axis=0)
        pos10, dnf10, S, W, pts = [], [], [], [], []
        for d in self.drivers:
            h = hist[hist.driver == d]
            p, x = h["position"].to_numpy(float), h["dnf"].to_numpy(float)
            pos10.append(np.r_[np.full(10, np.nan), p][-10:])
            dnf10.append(np.r_[np.full(10, np.nan), x][-10:])
            s_, w_ = self._ewm_state(p)
            S.append(s_), W.append(w_)
            pts.append(h.loc[h.season == season, "points"].sum())
        self.pos, self.dnf = tile(pos10), tile(dnf10)
        self.S, self.W, self.spts = tile(S), tile(W), tile(pts)

        team = (hist.groupby(["race_id", "team_line"], as_index=False)
                    .agg(date=("date", "first"), pos=("position", "mean"), dnf=("dnf", "mean"))
                    .sort_values("date"))
        tpos5, tdnf10, tS, tW, tsum, tcnt = [], [], [], [], [], []
        for t in self.team_ids:
            h = team[team.team_line == t]
            p, x = h["pos"].to_numpy(float), h["dnf"].to_numpy(float)
            tpos5.append(np.r_[np.full(5, np.nan), p][-5:])
            tdnf10.append(np.r_[np.full(10, np.nan), x][-10:])
            s_, w_ = self._ewm_state(p)
            tS.append(s_), tW.append(w_)
            cur = h[h.race_id // 100 == season]["pos"]
            tsum.append(cur.sum()), tcnt.append(len(cur))
        self.tpos, self.tdnf = tile(tpos5), tile(tdnf10)
        self.tS, self.tW, self.tsum, self.tcnt = tile(tS), tile(tW), tile(tsum), tile(tcnt)

    def _ewm_state(self, x):
        """Running numerator/denominator of pandas' ewm(adjust=True, ignore_na=True)."""
        s = w = 0.0
        for v in x[~np.isnan(x)]:
            s, w = s * (1 - self.alpha) + v, w * (1 - self.alpha) + 1
        return s, w

    def features(self):
        """Current dynamic feature values, each (n, k)."""
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            team = {"team_form5": np.nanmean(self.tpos, -1), "team_dnf10": np.nanmean(self.tdnf, -1),
                    "team_form_ewm": self.tS / self.tW,
                    "team_season_form": np.where(self.tcnt > 0, self.tsum / self.tcnt, np.nan)}
            f = {"drv_form5": np.nanmean(self.pos[..., -5:], -1),
                 "drv_dnf10": np.nanmean(self.dnf, -1),
                 "drv_form_ewm": np.where(self.W > 0, self.S / self.W, np.nan),
                 "season_pts_before": self.spts,
                 "champ_rank_before": (self.spts[:, None, :] > self.spts[:, :, None]).sum(-1) + 1.0}
        t_of = self.onehot.argmax(1)
        f.update({c: v[:, t_of] for c, v in team.items()})
        return f

    def predict(self, rnd):
        n, k = self.n, len(self.drivers)
        base = self.base[rnd][self.cols].to_numpy(float)
        X = np.repeat(base[None], n, axis=0)
        for c, v in self.features().items():
            if c in self.cols:
                X[:, :, self.cols.index(c)] = v
        X = pd.DataFrame(X.reshape(n * k, -1), columns=self.cols)
        mu = self.model.finish.predict(X[self.model.finish_features]).reshape(n, k)
        p = self.model.dnf.predict_proba(X[self.model.dnf_features])[:, 1].reshape(n, k)
        return mu, p

    def update(self, pos, dnf, race_points):
        pos, dnf = pos.astype(float), dnf.astype(float)
        self.pos = np.concatenate([self.pos[..., 1:], pos[..., None]], -1)
        self.dnf = np.concatenate([self.dnf[..., 1:], dnf[..., None]], -1)
        self.S, self.W = self.S * (1 - self.alpha) + pos, self.W * (1 - self.alpha) + 1
        self.spts = self.spts + race_points
        cnt = self.onehot.sum(0)
        tpos, tdnf = pos @ self.onehot / cnt, dnf @ self.onehot / cnt
        self.tpos = np.concatenate([self.tpos[..., 1:], tpos[..., None]], -1)
        self.tdnf = np.concatenate([self.tdnf[..., 1:], tdnf[..., None]], -1)
        self.tS, self.tW = self.tS * (1 - self.alpha) + tpos, self.tW * (1 - self.alpha) + 1
        self.tsum, self.tcnt = self.tsum + tpos, self.tcnt + 1


def simulate_season(season, fut, comp, remaining, lineup, start_drv, start_team,
                    sigma=SEASON_SIGMA, tau=SEASON_TAU, n=N_SIMS, seed=0, form=None):
    """Returns (drivers table, constructors table) of probabilities.
    form: FrozenForm (default) or EvolvingForm."""
    rng = np.random.default_rng(seed)
    drivers = lineup["driver"].tolist()
    teams = lineup["team"].tolist()
    team_ids = sorted(set(teams))
    k = len(drivers)
    form = form or FrozenForm(fut, comp, drivers)
    t_idx = np.array([team_ids.index(t) for t in teams])
    shock = (rng.normal(0, tau, (n, len(team_ids)))[:, t_idx]
             + rng.normal(0, tau / 2, (n, k)))
    race_pts = _points_table(RACE_POINTS, k)
    sprint_pts = _points_table(SPRINT_POINTS.get(season, [8, 7, 6, 5, 4, 3, 2, 1]), k)
    pts = np.zeros((n, k))
    wins = np.zeros((n, k))

    for r in remaining:
        mu0, p_dnf0 = form.predict(r["round"])
        mu = mu0 + shock
        for kind in (["sprint"] if r["sprint"] else []) + ["race"]:
            p_dnf = p_dnf0 * (0.5 if kind == "sprint" else 1.0)
            dnf = rng.random((n, k)) < p_dnf
            score = np.where(dnf, 1e6 + rng.random((n, k)), mu + rng.normal(0, sigma, (n, k)))
            pos = score.argsort(axis=1).argsort(axis=1) + 1
            earned = (sprint_pts if kind == "sprint" else race_pts)[pos]
            pts += earned
            if kind == "race":
                wins += pos == 1
                form.update(pos, dnf, earned)

    # drivers: everyone in the standings (some may have left the grid) + current lineup
    all_drv = list(dict.fromkeys(list(start_drv) + drivers))
    total = np.tile([start_drv.get(d, 0.0) for d in all_drv], (n, 1))
    total[:, [all_drv.index(d) for d in drivers]] += pts
    drv = _summarize(total, all_drv, rng)
    drv["race wins (exp)"] = pd.Series(wins.mean(0), index=drivers)
    drv["points now"] = [start_drv.get(d, 0.0) for d in drv.index]

    all_team = list(dict.fromkeys(list(start_team) + team_ids))
    ttotal = np.tile([start_team.get(t, 0.0) for t in all_team], (n, 1))
    for j, t in enumerate(teams):
        ttotal[:, all_team.index(t)] += pts[:, j]
    team = _summarize(ttotal, all_team, rng)
    team["points now"] = [start_team.get(t, 0.0) for t in team.index]
    return drv, team


def _summarize(total, ids, rng):
    jitter = rng.random(total.shape) * 1e-6  # random tie-break
    rank = (-(total + jitter)).argsort(axis=1).argsort(axis=1) + 1
    return pd.DataFrame({"P(champion)": (rank == 1).mean(0), "P(top 3)": (rank <= 3).mean(0),
                         "exp. final points": total.mean(0)}, index=ids)


def season_odds(season, after_round, results, quali, sprint, sigma=SEASON_SIGMA,
                tau=SEASON_TAU, n=N_SIMS, evolving=None):
    train, fut, remaining, lineup = prepare(season, after_round, results, quali, sprint)
    start_drv = standings(season, after_round, "driver")
    start_team = standings(season, after_round, "constructor")
    if not remaining:
        sys.exit("No races left after that round.")
    model = fit_season_model(train)
    comp = model.components(fut)
    evolving = EVOLVING_FORM if evolving is None else evolving
    form = EvolvingForm(model, train, fut, lineup, season, n) if evolving else None
    return simulate_season(season, fut, comp, remaining, lineup, start_drv, start_team,
                           sigma, tau, n, form=form), lineup, remaining


def main():
    season, after = int(sys.argv[1]), int(sys.argv[2])
    results = pd.read_csv("data/results.csv")
    quali = pd.read_csv("data/qualifying.csv")
    sprint = pd.read_csv("data/sprint.csv")
    RAW.mkdir(parents=True, exist_ok=True)
    (drv, team), lineup, remaining = season_odds(season, after, results, quali, sprint)

    names = dict(zip(lineup.driver, lineup.driver_name))
    names.update(results.drop_duplicates("driver", keep="last").set_index("driver")["driver_name"])
    n_sprints = sum(r["sprint"] for r in remaining)
    print(f"\n{season} championship odds after round {after}: {len(remaining)} races "
          f"({n_sprints} sprint{"" if n_sprints == 1 else "s"}) left, {N_SIMS:,} simulated seasons\n")

    def show(t, label, name_map=None, rows=10):
        t = t.sort_values(["P(champion)", "exp. final points"], ascending=False).head(rows).copy()
        t.index = [name_map.get(i, i) if name_map else i for i in t.index]
        t.index.name = label
        for c in ("P(champion)", "P(top 3)"):
            t[c] = t[c].map(lambda x: "<1%" if 0 < x < 0.005 else f"{x:.0%}")
        for c in t.columns:
            if c not in ("P(champion)", "P(top 3)"):
                t[c] = t[c].round(1)
        print(t.to_string(), "\n")

    show(drv, "Drivers", names)
    show(team, "Constructors", rows=5)

    season_done = results[results.season == season]["round"].max() == len(schedule(season))
    if season_done:  # past season: compare with what actually happened
        final = standings(season, None, "driver")
        final_t = standings(season, None, "constructor")
        champ, champ_t = max(final, key=final.get), max(final_t, key=final_t.get)
        print(f"Actual champion: {names.get(champ, champ)} ({final[champ]:.0f} pts), "
              f"given {drv['P(champion)'].get(champ, 0):.0%} after round {after}.")
        print(f"Actual constructors' champion: {champ_t} ({final_t[champ_t]:.0f} pts), "
              f"given {team['P(champion)'].get(champ_t, 0):.0%}.")


if __name__ == "__main__":
    main()
