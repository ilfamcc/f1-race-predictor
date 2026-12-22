"""Turn raw results + qualifying into one row per (race, driver) with pre-race features.

Every "form" feature uses only races strictly BEFORE the one being predicted
(groupby + shift(1)), so there is no leakage from the race outcome. Rows whose
`position` is NaN (an upcoming race) still get features, which is how predict.py works.
"""
import numpy as np
import pandas as pd

# Teams that were renamed/rebranded: map to one lineage so team form carries over.
TEAM_LINEAGE = {
    "force_india": "aston_martin", "racing_point": "aston_martin",
    "toro_rosso": "rb", "alphatauri": "rb",
    "renault": "alpine", "lotus_f1": "alpine",
    "sauber": "audi", "alfa": "audi",
    "marussia": "manor",
}
FINISHED = ("Finished", "Lapped")

BASE_FEATURES = [
    "grid", "quali_pos", "quali_gap_pct", "teammate_quali_delta",
    "drv_form5", "drv_gain10", "drv_dnf10", "drv_circuit_avg", "drv_circuit_n",
    "team_form5", "team_dnf10",
    "season_pts_before", "champ_rank_before", "round", "n_starters",
]
# How much the grid order has held at this circuit in past races (Monaco high, Spa lower)
CIRCUIT_FEATURES = ["circuit_grid_corr"]
# Saturday sprint on the same weekend (2021+, ~6 races/yr); NaN on normal weekends
SPRINT_FEATURES = ["sprint_pos", "sprint_gain"]
# Form that fades old races out gradually, and team form within the current season only
RECENCY_FEATURES = ["drv_form_ewm", "team_form_ewm", "team_season_form"]
# Used by the retirement model only: share of cars that failed to finish here in past races
RETIREMENT_FEATURES = ["circuit_dnf_rate"]
# Pre-weekend model (championship.py): only what's known before the weekend starts,
# i.e. no grid / qualifying / sprint / practice from the race itself.
SEASON_FEATURES = [
    "drv_form5", "drv_gain10", "drv_dnf10", "drv_circuit_avg", "drv_circuit_n",
    "team_form5", "team_dnf10", "season_pts_before", "champ_rank_before",
    "circuit_grid_corr", "drv_form_ewm", "team_form_ewm", "team_season_form",
    "drv_grid_form5", "team_grid_form5", "drv_quali_gap5",
]
# Features tied to a specific track (recomputed per future race, not frozen)
CIRCUIT_SPECIFIC = ["drv_circuit_avg", "drv_circuit_n", "circuit_grid_corr", "circuit_dnf_rate"]
# From fetch_practice.py (OpenF1, 2023+). NaN for earlier races: the model handles missing values.
PRACTICE_FEATURES = ["fp_best_gap_pct", "fp_longrun_gap_pct", "fp_longrun_rank", "fp_laps_rel"]
FEATURES = BASE_FEATURES + CIRCUIT_FEATURES + SPRINT_FEATURES + RECENCY_FEATURES + PRACTICE_FEATURES
EWM_HALFLIFE = 3  # races


def _rolling_prior(df, key, col, window):
    """Mean of `col` over the previous `window` rows of each `key` group (excludes current)."""
    return df.groupby(key)[col].transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())


def _ewm_prior(df, key, col, halflife=EWM_HALFLIFE):
    """Exponentially weighted mean of `col` over previous rows of each `key` group."""
    return df.groupby(key)[col].transform(
        lambda s: s.shift(1).ewm(halflife=halflife, ignore_na=True).mean())


def build_features(results, quali, practice=None, sprint=None):
    df = results.merge(
        quali[["season", "round", "driver", "quali_pos", "quali_best"]],
        on=["season", "round", "driver"], how="left")

    # --- sprint race this weekend ---
    if sprint is None or sprint.empty:
        sprint = pd.DataFrame(columns=["season", "round", "driver", "sprint_grid", "sprint_pos"])
    df = df.merge(sprint[["season", "round", "driver", "sprint_grid", "sprint_pos"]],
                  on=["season", "round", "driver"], how="left")
    df["sprint_pos"] = df["sprint_pos"].astype(float)
    df["sprint_gain"] = df["sprint_grid"].astype(float) - df["sprint_pos"]

    # --- practice pace (matched by car number) ---
    if practice is None or practice.empty:
        practice = pd.DataFrame(columns=["season", "round", "number", "fp_best_gap_pct",
                                         "fp_longrun_gap_pct", "fp_longrun_rank", "fp_laps"])
    df = df.merge(practice[["season", "round", "number", "fp_best_gap_pct",
                            "fp_longrun_gap_pct", "fp_longrun_rank", "fp_laps"]],
                  on=["season", "round", "number"], how="left")
    for c in ("fp_best_gap_pct", "fp_longrun_gap_pct", "fp_longrun_rank", "fp_laps"):
        df[c] = df[c].astype(float)
    # laps relative to the race median (sprint weekends have 1 session, normal weekends 3)
    df["fp_laps_rel"] = df["fp_laps"] / df.groupby(["season", "round"])["fp_laps"].transform("median")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "driver"]).reset_index(drop=True)
    df["team_line"] = df["team"].replace(TEAM_LINEAGE)
    df["race_id"] = df["season"] * 100 + df["round"]

    # --- this weekend: grid & qualifying ---
    n = df.groupby("race_id")["driver"].transform("count")
    df["n_starters"] = n
    df["grid"] = df["grid"].where(df["grid"] > 0, n)  # 0 = pit-lane start -> back of grid
    df["quali_pos"] = df["quali_pos"].fillna(df["grid"])
    pole = df.groupby("race_id")["quali_best"].transform("min")
    df["quali_gap_pct"] = ((df["quali_best"] / pole - 1) * 100).clip(upper=5)
    tm = df.groupby(["race_id", "team"])["quali_pos"].transform("sum") - df["quali_pos"]
    cnt = df.groupby(["race_id", "team"])["quali_pos"].transform("count")
    df["teammate_quali_delta"] = np.where(cnt == 2, df["quali_pos"] - tm, np.nan)

    # --- driver history ---
    df["finished"] = df["status"].fillna("").str.startswith(FINISHED) | df["status"].fillna("").str.startswith("+")
    df["finished"] = df["finished"].astype(float).where(df["position"].notna())  # unknown for upcoming races
    df["dnf"] = 1 - df["finished"].astype(float)
    df["gain"] = df["grid"] - df["position"]
    df["drv_form5"] = _rolling_prior(df, "driver", "position", 5)
    df["drv_gain10"] = _rolling_prior(df, "driver", "gain", 10)
    df["drv_dnf10"] = _rolling_prior(df, "driver", "dnf", 10)
    df["drv_form_ewm"] = _ewm_prior(df, "driver", "position")
    df["drv_grid_form5"] = _rolling_prior(df, "driver", "quali_pos", 5)
    df["drv_quali_gap5"] = _rolling_prior(df, "driver", "quali_gap_pct", 5)
    g = df.groupby(["driver", "circuit"])["position"]
    df["drv_circuit_avg"] = g.transform(lambda s: s.shift(1).expanding().mean())
    df["drv_circuit_n"] = g.transform(lambda s: s.shift(1).notna().cumsum()).fillna(0)

    # --- team history (aggregate to one row per team per race first) ---
    team = (df.groupby(["race_id", "team_line"], as_index=False)
              .agg(date=("date", "first"), pos=("position", "mean"), dnf=("dnf", "mean"),
                   qpos=("quali_pos", "mean"))
              .sort_values("date"))
    team["team_form5"] = _rolling_prior(team, "team_line", "pos", 5)
    team["team_dnf10"] = _rolling_prior(team, "team_line", "dnf", 10)
    team["team_form_ewm"] = _ewm_prior(team, "team_line", "pos")
    team["team_grid_form5"] = _rolling_prior(team, "team_line", "qpos", 5)
    team["season"] = team["race_id"] // 100
    team["team_season_form"] = team.groupby(["season", "team_line"])["pos"].transform(
        lambda s: s.shift(1).expanding().mean())
    df = df.merge(team[["race_id", "team_line", "team_form5", "team_dnf10",
                        "team_form_ewm", "team_season_form", "team_grid_form5"]],
                  on=["race_id", "team_line"], how="left")

    # --- circuit: how well has grid order predicted the result here before? ---
    races = (df.groupby("race_id")
               .apply(lambda g: pd.Series({
                   "circuit": g["circuit"].iloc[0], "date": g["date"].iloc[0],
                   "corr": g["grid"].corr(g["position"], method="spearman"),
                   "dnf": g["dnf"].mean()}),
                   include_groups=False)
               .sort_values("date").reset_index())
    races["circuit_grid_corr"] = races.groupby("circuit")["corr"].transform(
        lambda s: s.shift(1).expanding().mean())
    races["circuit_dnf_rate"] = races.groupby("circuit")["dnf"].transform(
        lambda s: s.shift(1).expanding().mean())
    df = df.merge(races[["race_id", "circuit_grid_corr", "circuit_dnf_rate"]], on="race_id", how="left")

    # --- championship standing going into the race ---
    df["season_pts_before"] = (df.groupby(["season", "driver"])["points"]
                                 .transform(lambda s: s.shift(1).fillna(0).cumsum()))
    df["champ_rank_before"] = (df.groupby("race_id")["season_pts_before"]
                                 .rank(ascending=False, method="min"))
    return df
