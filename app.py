"""F1 Race Predictor: interactive dashboard.   Run:  .venv/bin/streamlit run app.py

Pages
  Race prediction     predicted order + win / podium / points / retirement chances
  Championship odds   title odds after any round, and how they moved over the season
  How accurate is it? backtest results, so the numbers come with context
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import championship as C
from predict import NoQualifying, load_inputs, predict_race

st.set_page_config(page_title="F1 Race Predictor", page_icon="🏎️", layout="wide")

# ---------- chart styling (dataviz reference palette, validated light + dark) ----------
DARK = getattr(st.context.theme, "type", "light") == "dark"
PAL = ({"surface": "#171614", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030",
        "axis": "#474747", "bar": "#338ced",
        "series": ["#338ced", "#e76624", "#00a888", "#d28e05"]} if DARK else
       {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7",
        "axis": "#c2c2c2", "bar": "#257de0",
        "series": ["#257de0", "#f47230", "#00b894", "#f2a600"]})


def style(chart):
    # transparent so charts sit on the page itself; PAL["surface"] is the page colour
    # (measured), used for the 2px rings around points
    return (chart.configure(background="transparent", font="sans-serif")
            .configure_view(stroke=None)
            .configure_axis(labelColor=PAL["ink2"], titleColor=PAL["ink2"], gridColor=PAL["grid"],
                            gridWidth=1, domainColor=PAL["axis"], tickColor=PAL["axis"],
                            labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
            .configure_legend(labelColor=PAL["ink2"], titleColor=PAL["ink2"], labelFontSize=12,
                              orient="top", title=None, symbolStrokeWidth=2)
            .configure_title(color=PAL["ink"], fontSize=14, anchor="start", fontWeight="normal"))


def ranked_bars(df, label, value, title, tooltip):
    """Ranked horizontal bars, one hue, value at the tip, hover tooltip."""
    df = df.assign(_label=df[value].map(pct))
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort="-x", title=None, axis=alt.Axis(ticks=False, domain=False)),
        x=alt.X(f"{value}:Q", title=None,
                scale=alt.Scale(domain=[0, min(1.0, df[value].max() * 1.15) or 1]),  # room for labels
                axis=alt.Axis(format="%", tickCount=5, grid=True, domain=False)),
        tooltip=tooltip)
    bars = base.mark_bar(size=18, cornerRadiusEnd=4, color=PAL["bar"])
    text = base.mark_text(align="left", dx=6, color=PAL["ink"], fontSize=12).encode(
        text="_label:N")
    return style((bars + text).properties(title=title, height=alt.Step(30)))


def surname(name):
    return name.split()[-1]


def pct(x):
    return "<1%" if 0 < x < 0.005 else f"{x:.0%}"


# ---------- cached data ----------
@st.cache_resource
def inputs():
    return load_inputs()


@st.cache_data
def race_prediction(season, rnd):
    race, is_past = predict_race(season, rnd, **inputs(), log=lambda *_: None)
    return race, is_past


@st.cache_data(show_spinner=False)
def title_odds(season, after, n=C.N_SIMS):
    d = inputs()
    C.RAW.mkdir(parents=True, exist_ok=True)
    (drv, team), lineup, remaining = C.season_odds(season, after, d["results"], d["quali"],
                                                   d["sprint"], n=n)
    return drv, team, lineup, remaining


def history_path(season):
    return Path(f"data/odds_history_{season}.csv")


def compute_history(season, n_rounds, progress):
    rows = []
    for after in range(1, n_rounds):
        progress.progress(after / (n_rounds - 1), text=f"Simulating the season after round {after}...")
        drv, team, _, _ = title_odds(season, after, n=4000)
        rows += [{"after": after, "driver": d, "p": p} for d, p in drv["P(champion)"].items()]
    out = pd.DataFrame(rows)
    out.to_csv(history_path(season), index=False)
    return out


d = inputs()
results = d["results"]
names = results.drop_duplicates("driver", keep="last").set_index("driver")["driver_name"].to_dict()
races = results[["season", "round", "race"]].drop_duplicates()

page = st.sidebar.radio("Page", ["Race prediction", "Championship odds", "How accurate is it?"])
st.sidebar.caption("Data: Jolpica F1 API (2014-2026) and OpenF1. "
                   "Models are retrained by `train.py`.")

# =====================================================================================
if page == "Race prediction":
    st.title("🏎️ Race prediction")
    c1, c2, c3 = st.columns([1, 2, 2])
    season = c1.selectbox("Season", sorted(races.season.unique(), reverse=True))
    opts = races[races.season == season].sort_values("round")
    rnd = c2.selectbox("Race", opts["round"], index=len(opts) - 1,
                       format_func=lambda r: f"Round {r}: {opts.set_index('round').race[r]}")
    with c3.expander("Upcoming race (after qualifying)"):
        up_season = st.number_input("Season", 2014, 2100, int(races.season.max()) + 1)
        up_round = st.number_input("Round", 1, 30, 1)
        if st.button("Predict upcoming race"):
            season, rnd = int(up_season), int(up_round)

    try:
        with st.spinner("Simulating the race 10,000 times..."):
            race, is_past = race_prediction(int(season), int(rnd))
    except NoQualifying as e:
        st.info(str(e))
        st.stop()

    st.subheader(f"{race.race.iloc[0]} {season}")
    fav = race.loc[race.p_win.idxmax()]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Favourite", surname(fav.driver_name), f"{fav.p_win:.0%} to win", delta_color="off", delta_arrow="off")
    pole = race.loc[race.grid.idxmin()]
    k2.metric("Pole position", surname(pole.driver_name), f"{pole.p_win:.0%} to win", delta_color="off", delta_arrow="off")
    k3.metric("Most likely to retire", surname(race.loc[race.p_dnf.idxmax()].driver_name),
              f"{race.p_dnf.max():.0%} chance", delta_color="off", delta_arrow="off")
    if is_past:
        w = race[race.actual == 1].iloc[0]
        k4.metric("Actual winner", surname(w.driver_name), f"given {w.p_win:.0%}", delta_color="off", delta_arrow="off")

    left, right = st.columns([2, 3])
    with left:
        top = race[race.p_win >= 0.005].assign(name=lambda x: x.driver_name)
        st.altair_chart(ranked_bars(
            top, "name", "p_win", "Chance of winning",
            [alt.Tooltip("name:N", title="Driver"), alt.Tooltip("team:N", title="Team"),
             alt.Tooltip("grid:Q", title="Grid"), alt.Tooltip("p_win:Q", title="Win", format=".1%"),
             alt.Tooltip("p_podium:Q", title="Podium", format=".0%")]), theme=None, width="stretch")
        st.caption(f"Drivers with at least a 0.5% chance. {len(race) - len(top)} others are below that.")
    with right:
        table = pd.DataFrame({
            "Driver": race.driver_name, "Team": race.team, "Grid": race.grid.astype(int),
            "Win": race.p_win.map(pct), "Podium": race.p_podium.map(pct),
            "Points": race.p_points.map(pct), "Retire": race.p_dnf.map(pct)})
        if is_past:
            table["Actual"] = race.actual
        table.index.name = "Predicted"
        st.dataframe(table, height=min(38 + 35 * len(table), 820), width="stretch")
    st.caption("Predicted = most likely finishing order. The chances come from simulating the race, "
               "so a driver lower in the order can have a higher win chance."
               + (" This race is in the model's training data, so it's a demonstration, not a test: "
                  "see *How accurate is it?* for honest results." if is_past else ""))

# =====================================================================================
elif page == "Championship odds":
    st.title("🏆 Championship odds")
    c1, c2 = st.columns([1, 3])
    season = c1.selectbox("Season", [s for s in sorted(races.season.unique(), reverse=True) if s >= 2015])
    n_rounds = int(races[races.season == season]["round"].max())
    after = c2.slider("Odds after round", 1, n_rounds - 1, n_rounds // 2)

    with st.spinner(f"Simulating the rest of {season} 10,000 times..."):
        try:
            drv, team, lineup, remaining = title_odds(int(season), int(after))
        except SystemExit as e:
            st.error(str(e))
            st.stop()
    n_sprint = sum(r["sprint"] for r in remaining)
    st.caption(f"{len(remaining)} races ({n_sprint} sprint{'s' if n_sprint != 1 else ''}) left after "
               f"round {after}, simulated 10,000 times from the official standings.")

    drv = drv.assign(name=[names.get(i, i) for i in drv.index])
    team = team.assign(name=team.index)
    left, right = st.columns(2)
    for col, t, label in ((left, drv, "Drivers' title"), (right, team, "Constructors' title")):
        with col:
            show = t[t["P(champion)"] >= 0.005]
            if len(show) < 3:
                show = t.nlargest(3, "P(champion)")
            st.altair_chart(ranked_bars(
                show.reset_index(drop=True), "name", "P(champion)", f"Chance of winning the {label.lower()}",
                [alt.Tooltip("name:N", title="Name"),
                 alt.Tooltip("P(champion):Q", title="Champion", format=".1%"),
                 alt.Tooltip("P(top 3):Q", title="Top 3", format=".0%"),
                 alt.Tooltip("points now:Q", title="Points now"),
                 alt.Tooltip("exp. final points:Q", title="Expected final points", format=".0f")]),
                theme=None, width="stretch")
            tab = t.sort_values(["P(champion)", "exp. final points"], ascending=False).head(10)
            st.dataframe(pd.DataFrame({
                "Name": tab.name, "Points now": tab["points now"].astype(int),
                "Expected final": tab["exp. final points"].round(0).astype(int),
                "Champion": tab["P(champion)"].map(pct), "Top 3": tab["P(top 3)"].map(pct)}),
                hide_index=True, width="stretch")

    season_done = n_rounds == len(C.schedule(int(season)))
    if season_done:
        final = C.standings(int(season), None, "driver")
        champ = max(final, key=final.get)
        st.info(f"**Actual champion:** {names.get(champ, champ)} ({final[champ]:.0f} points), "
                f"given {drv['P(champion)'].get(champ, 0):.0%} after round {after}.")

    st.subheader("How the title odds moved")
    hist_file = history_path(int(season))
    if hist_file.exists():
        hist = pd.read_csv(hist_file)
    else:
        st.write("Title odds after every round of the season. This simulates the season "
                 f"{n_rounds - 1} times and takes a couple of minutes the first time; "
                 "the result is saved for next time.")
        if st.button(f"Compute odds for every round of {season}"):
            hist = compute_history(int(season), n_rounds, st.progress(0.0))
            st.rerun()
        st.stop()

    top = (hist.groupby("driver").p.max().sort_values(ascending=False).head(4).index.tolist())
    h = hist[hist.driver.isin(top)].assign(name=lambda x: x.driver.map(lambda i: names.get(i, i)))
    order = [names.get(i, i) for i in top]
    color = alt.Color("name:N", scale=alt.Scale(domain=order, range=PAL["series"]),
                      legend=alt.Legend(title=None))
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["after"], empty=False)
    base = alt.Chart(h).encode(
        x=alt.X("after:Q", title="After round", scale=alt.Scale(domain=[1, n_rounds - 1], nice=False),
                axis=alt.Axis(tickMinStep=1, format="d", grid=False)),
        y=alt.Y("p:Q", title=None, scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", tickCount=5, domain=False)))
    lines = base.mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round").encode(color=color)
    last = h[h.after == h.after.max()]
    end_dots = alt.Chart(last).mark_point(filled=True, size=70, opacity=1, stroke=PAL["surface"],
                                          strokeWidth=2).encode(
        x="after:Q", y="p:Q", color=color)
    leader = last.nlargest(1, "p")
    end_label = alt.Chart(leader).mark_text(align="left", dx=9, color=PAL["ink"], fontSize=12).encode(
        x="after:Q", y="p:Q", text="name:N")
    wide = h.pivot_table(index="after", columns="name", values="p").reset_index()
    rule = alt.Chart(wide).mark_rule(color=PAL["axis"], strokeWidth=1).encode(
        x="after:Q", opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("after:Q", title="After round")] +
                [alt.Tooltip(f"{n}:Q", format=".0%") for n in order if n in wide]
    ).add_params(nearest)
    hover_dots = base.mark_point(filled=True, size=70, opacity=1, stroke=PAL["surface"],
                                 strokeWidth=2).encode(color=color).transform_filter(nearest)
    selected = alt.Chart(pd.DataFrame({"after": [after]})).mark_rule(
        color=PAL["ink2"], strokeWidth=1).encode(x="after:Q")
    chart = (selected + lines + rule + hover_dots + end_dots + end_label).properties(
        title=f"Chance of winning the {season} drivers' title", height=340)
    st.altair_chart(style(chart), theme=None, width="stretch")
    st.caption("The four drivers with the highest title chance at any point. The vertical line marks "
               "the round selected above. Each point is 4,000 simulated seasons.")
    with st.expander("Table view"):
        st.dataframe(wide.set_index("after").map(pct), width="stretch")

# =====================================================================================
else:
    st.title("📊 How accurate is it?")
    st.write("Every number here is from a **walk-forward backtest**: each season is predicted by "
             "a model trained only on earlier seasons, the way it would be used for real. "
             "Full details are in the README.")
    st.subheader("Finishing order (196 races, 2018-2026)")
    a, b, c = st.columns(3)
    a.metric("Average position error", "3.33 places", "grid order: 3.51", delta_color="off", delta_arrow="off")
    b.metric("Rank correlation with result", "0.666", "grid order: 0.624", delta_color="off", delta_arrow="off")
    c.metric("Predicted winner correct", "51%", "pole sitter: 54%", delta_color="off", delta_arrow="off")
    st.subheader("Race chances (71 races, 2024-2026, never used for tuning)")
    a, b, c = st.columns(3)
    a.metric("Win log loss (lower is better)", "1.237", "grid history: 1.358", delta_color="off", delta_arrow="off")
    b.metric("Podium Brier (lower is better)", "0.0638", "grid history: 0.0653", delta_color="off", delta_arrow="off")
    c.metric("Retirement AUC (0.5 = coin flip)", "0.56", "grid history: 0.58", delta_color="off", delta_arrow="off")
    st.subheader("Championship odds (27 checkpoints, 2018-2026)")
    a, b, c = st.columns(3)
    a.metric("Average chance given to the champion, 25% in", "61%", delta_color="off", delta_arrow="off")
    b.metric("... halfway", "72%", delta_color="off", delta_arrow="off")
    c.metric("... 75% in", "83%", delta_color="off", delta_arrow="off")
    st.markdown("""
**What it's good at:** the overall finishing order, and realistic win, podium and points chances.

**What it can't do:**
- **Beat "pole wins" at picking the single winner.** Race wins hinge on starts, safety cars and strategy.
- **Predict retirements.** They're essentially random before the race.
- **Catch late-season surges in car pace.** Qualifying isn't simulated: after round 18 of 2025, Verstappen
  got under 1% and finished 2 points short.
""")
