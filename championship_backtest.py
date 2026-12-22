"""Fit and check the championship simulation (championship.py).

Run:  .venv/bin/python championship_backtest.py

1. SIGMA (race-to-race luck for the pre-weekend model): walk-forward on single
   races 2018-2023, by win log loss, as in prob_backtest.py.
2. TAU (season-long luck per team/driver): championship odds at 25%, 50% and 75%
   of every season 2018-2026, by log loss on the actual champions, for both
   frozen form and evolving form (form updated after every simulated race). With only 27
   checkpoints there is no room for a held-out set, so TAU is fitted on all of them
   (one parameter, but treat these scores as optimistic).
"""
import numpy as np
import pandas as pd

import championship as C
from race_model import simulate
from train import load_data

SIGMAS = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
TAUS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
SEASONS = range(2018, 2027)
N = 4000

results = pd.read_csv("data/results.csv")
quali = pd.read_csv("data/qualifying.csv")
sprint = pd.read_csv("data/sprint.csv")
C.RAW.mkdir(parents=True, exist_ok=True)

# ---- 1. sigma for the pre-weekend race model ----
df = load_data()
df = df[df.position.notna()]
comps = []
for y in range(2018, 2024):
    print(f"  sigma: fitting {y}...", end="\r")
    comps.append(C.fit_season_model(df[df.season < y]).components(df[df.season == y]))
comp = pd.concat(comps)
ids = df.loc[comp.index, "race_id"]
winners = df.loc[comp.index, "position"] == 1
print("Race-to-race luck (sigma), pre-weekend model, races 2018-2023:" + " " * 10)
ll = {}
for s in SIGMAS:
    p = simulate(ids, comp, s, N)
    ll[s] = -np.log(p.loc[winners, "p_win"].clip(lower=1e-3)).mean()
    print(f"  sigma {s}: win log loss {ll[s]:.3f}")
sigma = min(ll, key=ll.get)
print(f"-> sigma = {sigma}\n")

# ---- 2. tau on championship checkpoints, frozen vs evolving form ----
rows = []
for season in SEASONS:
    n_rounds = results[results.season == season]["round"].max()
    final_d = C.standings(season, None, "driver")
    final_t = C.standings(season, None, "constructor")
    champ_d, champ_t = max(final_d, key=final_d.get), max(final_t, key=final_t.get)
    top3_d = set(sorted(final_d, key=final_d.get, reverse=True)[:3])
    for frac in (0.25, 0.5, 0.75):
        after = round(n_rounds * frac)
        print(f"  {season} after round {after}...", " " * 20, end="\r")
        train, fut, remaining, lineup = C.prepare(season, after, results, quali, sprint)
        model = C.fit_season_model(train)
        comp_s = model.components(fut)
        start_d = C.standings(season, after, "driver")
        start_t = C.standings(season, after, "constructor")
        for mode in ("frozen", "evolving"):
            for tau in TAUS:
                form = (C.EvolvingForm(model, train, fut, lineup, season, N)
                        if mode == "evolving" else None)
                drv, team = C.simulate_season(season, fut, comp_s, remaining, lineup, start_d,
                                              start_t, sigma, tau, N, form=form)
                rows.append({
                    "mode": mode, "season": season, "after": after, "frac": frac, "tau": tau,
                    "p_champ": drv["P(champion)"].get(champ_d, 0.0),
                    "p_champ_team": team["P(champion)"].get(champ_t, 0.0),
                    "top3_brier": ((drv["P(top 3)"] - drv.index.isin(top3_d)) ** 2).sum(),
                    "leader_won": max(start_d, key=start_d.get) == champ_d,
                    "champ": champ_d,
                })
res = pd.DataFrame(rows)
res["ll_d"] = -np.log(res.p_champ.clip(lower=1e-3))
res["ll_t"] = -np.log(res.p_champ_team.clip(lower=1e-3))
res.to_csv("data/championship_backtest.csv", index=False)

print("Season-long luck (tau), 27 checkpoints 2018-2026 (lower is better):" + " " * 10)
by_tau = res.groupby(["mode", "tau"])[["ll_d", "ll_t", "top3_brier"]].mean()
by_tau.columns = ["drivers' log loss", "constructors' log loss", "top-3 Brier (sum)"]
print(by_tau.round(3).to_string(), "\n")
score = by_tau["drivers' log loss"] + by_tau["constructors' log loss"]
best_tau = {m: score[m].idxmin() for m in ("frozen", "evolving")}
summary = pd.DataFrame({m: by_tau.loc[(m, t)] for m, t in best_tau.items()}).T
summary.insert(0, "best tau", pd.Series(best_tau))
print("Best of each:")
print(summary.round(3).to_string())
mode = min(best_tau, key=lambda m: score[(m, best_tau[m])])
tau = best_tau[mode]
diff = (res[(res["mode"] == "evolving") & (res.tau == best_tau["evolving"])].set_index(["season", "frac"])[["ll_d", "ll_t"]]
        - res[(res["mode"] == "frozen") & (res.tau == best_tau["frozen"])].set_index(["season", "frac"])[["ll_d", "ll_t"]]).sum(axis=1)
print(f"Evolving better at {(diff < 0).sum()} of {len(diff)} checkpoints "
      f"(combined log loss change {diff.mean():+.3f} ± {1.96 * diff.std() / np.sqrt(len(diff)):.3f})")
print(f"-> {mode} form, tau = {tau}\n")

best = res[(res["mode"] == mode) & (res.tau == tau)]
print("Probability given to the actual champion:")
tab = best.pivot_table(index="season", columns="frac", values="p_champ")
tab.columns = [f"after {int(c * 100)}%" for c in tab.columns]
tab["champion"] = best.groupby("season").champ.first()
print(tab.map(lambda x: f"{x:.0%}" if isinstance(x, float) else x).to_string(), "\n")

print("At each checkpoint: how often the points leader went on to win the title, and the")
print("model's average probability for the driver who actually won:")
for frac, g in best.groupby("frac"):
    print(f"  after {int(frac * 100)}%: leader went on to win {g.leader_won.mean():.0%} of seasons, "
          f"avg P(actual champion) {g.p_champ.mean():.0%}")
print(f"\nPaste into championship.py: SEASON_SIGMA = {sigma}, SEASON_TAU = {tau}, "
      f"EVOLVING_FORM = {mode == 'evolving'}")
