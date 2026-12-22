# F1 race result predictor

A machine-learning model that predicts the finishing order of a Formula 1 race from qualifying plus each driver's and team's recent form.

Try the dashboard online: [f1-race-predictor on Streamlit](https://f1-race-predictor-jgnbzu8wbzb62zr88jqkwr.streamlit.app)

Data: every race from 2014 to 2026 (275 races, ~5,600 driver results), from the free [Jolpica F1 API](https://github.com/jolpica/jolpica-f1) (the successor to Ergast).

## Results

The baseline to beat is "the race finishes in grid order". Qualifying alone is a strong predictor in F1, so a model that can't beat it adds nothing.

Walk-forward backtest, 196 races from 2018 to 2026. Each season is predicted by a model trained only on earlier seasons:

| | Winner correct | Podium overlap | Position error (MAE) | Rank correlation |
|---|---|---|---|---|
| Baseline: grid order | 54% | 68% | 3.51 | 0.624 |
| First model (gradient boosting) | 52% | 68% | 3.39 | 0.658 |
| Current model (+ circuit, sprint, recency features, tuned) | 51% | 68% | 3.33 | 0.666 |
| LightGBM LambdaRank (dropped) | 48% | 66% | 3.43 | 0.650 |

The model predicts the overall finishing order better than the grid. On the 2026 season alone (new regulations, unseen in training), MAE improved from 3.53 to 3.22 and rank correlation from 0.65 to 0.72.

It does not beat "pole wins" at picking the winner. Race wins depend on crashes, safety cars, strategy and reliability, which pre-race data can't see.

### Round 2: circuit, sprint, recency, tuning

Each idea was added to the base model on its own and scored race by race against it (walk-forward 2018-2026; negative = better):

| Change | Position error change | Verdict |
|---|---|---|
| Circuit overtaking difficulty (`circuit_grid_corr`) | −0.020 ± 0.020 | small gain |
| Sprint result (`sprint_pos`, `sprint_gain`) | −0.011 ± 0.014 | small gain (only ~6 races/yr) |
| Recency-weighted form (`*_ewm`, `team_season_form`) | −0.017 ± 0.033 | small gain |
| All three together | −0.054 ± 0.035 | gain outside the noise |
| Hyperparameter tuning (`tune.py`, tuned on 2018-2023 only) | 3.392 → 3.357 for base | small gain |

With tuning applied to both, the new features still improve on the base model in 7 of 9 seasons (−0.028 ± 0.028). They pick slightly fewer winners (99 vs 104 of 196), which is within noise. Recency-weighted team form became the third most important feature, after qualifying and grid position.

### Practice pace

Free-practice data comes from [OpenF1](https://openf1.org) (free, 2023 onward; `fetch_practice.py`). It adds one-lap pace, compound-adjusted long-run (race) pace and laps completed. It did not improve the model. Walk-forward on the 71 races from 2024 to 2026:

| | Winner correct | Podium overlap | Position error (MAE) | Rank correlation |
|---|---|---|---|---|
| Baseline: grid order | 59% | 67% | 3.25 | 0.678 |
| Model: base | 54% | 67% | 3.18 | 0.705 |
| + practice (one-lap & laps) | 51% | 66% | 3.19 | 0.701 |
| + practice (all, incl. long runs) | 52% | 66% | 3.20 | 0.700 |

Qualifying happens after practice and measures one-lap pace more precisely, so practice laps add little. Long-run pace is noisy because the data doesn't include fuel loads, and teams run very different ones. OpenF1 also only goes back to 2023, which leaves 1 to 3 seasons to learn from.

The saved model leaves practice out. To switch it on, set `USE_PRACTICE = True` in `train.py`. `predict.py` still shows each driver's practice race-pace rank.

### Round 3: retirements and win probabilities

`race_model.py` predicts the chance of each outcome, in three steps:

1. A retirement model gives P(driver doesn't finish), from driver and team reliability, the track's retirement history and grid position.
2. A finishing model gives the expected position if the driver finishes. It is trained only on drivers who finished.
3. Each race is simulated 10,000 times. Drivers retire at random by their retirement chance, and finishers are ordered by expected position plus random race luck (σ = 1.5 places, fitted on 2018-2023). Counting the outcomes gives win, podium and points chances.

Held-out test, 71 races from 2024 to 2026 (`prob_backtest.py`; lower is better except AUC):

| | Win log loss | Win Brier | Podium Brier | Points Brier | Retirement AUC |
|---|---|---|---|---|---|
| Grid-slot history (e.g. "pole wins X% of the time") | 1.358 | 0.0290 | 0.0653 | 0.1532 | 0.585 |
| Race model | 1.237 | 0.0292 | 0.0638 | 0.1446 | 0.559 |

The win, podium and points chances beat the baseline, and the win chances are reasonably calibrated: drivers given 25-50% won 40% of the time.

Retirements can't be predicted from pre-race data. The retirement model does no better than the grid baseline (0.5 AUC would be a coin flip). The simulation still uses it, because without retirements even the favourites would score points in almost every simulated race.

For the finishing order, the original point model is slightly better (MAE 3.13 vs 3.17), so `predict.py` takes the order from it and the chances from the simulation.

### Round 4: championship odds

`championship.py <season> <after round>` simulates the rest of a season 10,000 times, starting from the official standings and using each season's points system (sprints included). It gives drivers' and constructors' title chances, top-3 chances, expected final points and expected race wins.

Future races have no qualifying yet, so it uses a pre-weekend race model built on recent results, recent qualifying form and track history.

Form evolves inside the simulation. Each of the 10,000 simulated seasons keeps its own running form: after every simulated race the driver and team form, retirement record and championship position are updated, and the model is rerun for the next race. A driver on a run gets faster for the rest of that simulated season. Qualifying-based form stays frozen, because qualifying isn't simulated. For the first future race, the simulation's form values match the regular feature pipeline exactly.

`championship_backtest.py` fits two luck settings:

- Race-to-race luck, σ = 1.5 places, fitted on single races 2018-2023.
- Season-long luck, τ = 0.5 place per team plus half that per driver, so a car can improve or fall back over a season.

Frozen vs evolving form, 27 checkpoints (25%, 50% and 75% of each season 2018-2026), each with its best τ (lower is better):

| | Best τ | Drivers' log loss | Constructors' log loss | Top-3 Brier |
|---|---|---|---|---|
| Frozen form | 1.0 | 0.428 | 0.341 | 0.660 |
| Evolving form (default) | 0.5 | 0.407 | 0.317 | 0.655 |

Evolving form was better at 21 of 27 checkpoints. Probability it gives the actual champion:

| Season | 25% | 50% | 75% | Champion |
|---|---|---|---|---|
| 2018 | 59% | 52% | 97% | Hamilton |
| 2019 | 56% | 85% | 100% | Hamilton |
| 2020 | 75% | 91% | 100% | Hamilton |
| 2021 | 51% | 35% | 37% | Verstappen |
| 2022 | 47% | 86% | 100% | Verstappen |
| 2023 | 77% | 100% | 100% | Verstappen |
| 2024 | 68% | 69% | 91% | Verstappen |
| 2025 | 26% | 39% | 24% | Norris |
| 2026 | 93% | 87% | 100% | Antonelli |

With only 27 checkpoints, τ and the choice of evolving form were fitted on the same seasons they're scored on, so these numbers are somewhat optimistic. Late surges driven by car pace are still underrated, because qualifying isn't simulated: after round 18 of 2025 Verstappen got under 1%, and he finished 2 points short of the title.

### What the model uses

All features use only information available before the race:

| Feature | Meaning |
|---|---|
| `quali_pos`, `grid` | Qualifying and starting position (most important by far) |
| `quali_gap_pct` | % slower than pole: separates "P2 by 0.01s" from "P2 by 0.5s" |
| `teammate_quali_delta` | Qualified ahead of or behind the teammate |
| `team_form5` | Team's average finish over its last 5 races (third most important) |
| `drv_form5`, `drv_gain10`, `drv_dnf10` | Driver's recent finishes, places gained on race day, retirement rate |
| `drv_circuit_avg` | Driver's past average at this track |
| `season_pts_before`, `champ_rank_before` | Championship standing going in |
| `team_form_ewm`, `drv_form_ewm`, `team_season_form` | Form with recent races weighted more, and team form this season only |
| `circuit_grid_corr` | How closely finishing order has matched grid order at this track in the past |
| `sprint_pos`, `sprint_gain` | Saturday sprint result on sprint weekends |
| `circuit_dnf_rate` | Share of cars that retired at this track in past races (retirement model only) |
| `drv_grid_form5`, `team_grid_form5`, `drv_quali_gap5` | Recent qualifying form (championship model only, where future qualifying is unknown) |

## Dashboard

```bash
.venv/bin/streamlit run app.py
```

The dashboard has three pages:

- Race prediction: pick any race from 2014-2026, or an upcoming one after qualifying. It shows the predicted order, each driver's win, podium, points and retirement chances, and the actual result for past races.
- Championship odds: pick a season and a round to see drivers' and constructors' title chances, and how the odds moved over the season. The season history is computed once and saved in `data/odds_history_<season>.csv`.
- How accurate is it?: the backtest results behind the numbers.

The chart colours are a colourblind-safe palette, checked against the light and dark backgrounds.

## Usage

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python fetch_data.py       # download/refresh results & qualifying (cached per season)
.venv/bin/python fetch_practice.py   # download/refresh practice pace from OpenF1 (~20 min first time)
.venv/bin/python train.py            # train, evaluate on 2025 + 2026, save model.joblib + race_model.joblib
.venv/bin/python backtest.py         # walk-forward backtest 2018-2026, one feature group at a time
.venv/bin/python tune.py             # hyperparameter search (2018-2023)
.venv/bin/python prob_backtest.py    # evaluate win/podium/retirement probabilities
.venv/bin/python championship.py 2026 12        # title odds after round 12 of 2026
.venv/bin/python championship_backtest.py       # fit season luck, check odds on 2018-2026
.venv/bin/python predict.py 2027 1   # predict a race (run after qualifying)
.venv/bin/python predict.py 2026 23  # replay a past race vs actual result
```

During a season: after each race, run `fetch_data.py` then `train.py`. After Saturday's qualifying, run `predict.py <season> <round>`.

## Files

- `fetch_data.py` downloads results, qualifying and sprints to `data/`.
- `fetch_practice.py` downloads practice laps from OpenF1 and builds pace features.
- `features.py` builds the pre-race features, using only information from before each race.
- `train.py` trains and compares models and saves the final ones.
- `backtest.py` runs the season-by-season walk-forward evaluation and the feature-group comparison.
- `tune.py` runs the hyperparameter search.
- `race_model.py` holds the retirement model, the finishing model and the race simulation.
- `prob_backtest.py` fits race luck (σ) and evaluates the probabilities.
- `championship.py` computes drivers' and constructors' championship odds for the rest of a season.
- `championship_backtest.py` fits season-long luck (τ) and checks the odds on past seasons.
- `predict.py` predicts one race: finishing order plus win, podium, points and retirement chances.
- `app.py` is the Streamlit dashboard.

## Ideas to improve it

- Predict before qualifying, where practice pace may help more because there's no qualifying result yet.
- Add practice data for 2018-2022 via `fastf1`, which needs an F1 TV subscription.
- Add weather (rain shuffles the order) and tyre strategy.
- Give each driver their own race luck. Some drivers and cars swing more than others, but σ is the same for everyone.
- Pre-season odds, once the next season's driver lineup is known. The API doesn't have it until the season starts.
- Simulate qualifying inside the season simulation, so qualifying form evolves too and car development shows up.
