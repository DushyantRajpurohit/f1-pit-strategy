"""Features for the pit-call model. Everything here is known at the end of lap L.

Circuit priors (how long stints on each compound usually last at a track)
come only from races run BEFORE the row's race, so there is no leak from the
future into a season that is being tested.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COMPOUNDS = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
FUEL_S_PER_LAP = 0.03  # rough lap-time gain from fuel burn, used to correct pace

FEATURES = [
    "tyre_age",
    "compound_code",
    "stint",
    "dry_compounds_used",
    "must_stop",
    "laps_left",
    "race_frac",
    "position",
    "gap_ahead",
    "gap_behind",
    "ahead_pitted",
    "behind_pitted",
    "field_pitted",
    "field_pitted_3",
    "neutral_now",
    "neutral_new",
    # track_temperature is left out: it is close to unique per race, so the
    # model used it to recognise races (2025 PR-AUC 0.292 without it vs 0.281
    # with it, and 0.259 vs 0.177 on safety-car laps).
    "rainfall",
    "pace_delta",
    "deg_slope",
    "prior_stint_len",
    "age_vs_prior",
]


def stint_lengths(df: pd.DataFrame) -> pd.DataFrame:
    """One row per completed stint (ended by a pit stop, not the flag)."""
    s = (
        df.groupby(["session_key", "date", "circuit", "driver_number", "stint"])
        .agg(compound=("compound", "first"), length=("tyre_age", "max"), ended_by_pit=("pit_in", "any"))
        .reset_index()
    )
    return s[s["ended_by_pit"]]


def _priors(stints: pd.DataFrame, session_key, date: str, circuit: str) -> list[dict]:
    before = stints[stints["date"] < date]
    here = before[before["circuit"] == circuit]
    out = []
    for c in COMPOUNDS:
        h = here.loc[here["compound"] == c, "length"]
        a = before.loc[before["compound"] == c, "length"]
        val = h.median() if len(h) >= 3 else (a.median() if len(a) >= 3 else np.nan)
        out.append({"session_key": session_key, "compound": c, "prior_stint_len": val})
    return out


def circuit_priors(df: pd.DataFrame) -> pd.DataFrame:
    """Median stint length per (race, compound), from earlier races only.

    Same circuit if it has been raced before, otherwise all earlier races.
    """
    stints = stint_lengths(df)
    races = df[["session_key", "date", "circuit"]].drop_duplicates().sort_values("date")
    out = []
    for _, r in races.iterrows():
        out += _priors(stints, r["session_key"], r["date"], r["circuit"])
    return pd.DataFrame(out)


def priors_for(history: pd.DataFrame, session_key, date: str, circuit: str) -> pd.DataFrame:
    """Circuit priors for a race that isn't in `history` (a live one)."""
    return pd.DataFrame(_priors(stint_lengths(history), session_key, date, circuit))


def _pace(df: pd.DataFrame) -> pd.DataFrame:
    """Fuel-corrected pace on clean laps: delta to the stint's best so far, and
    the slope over the last 5 clean laps (seconds per lap of tyre age)."""
    clean = (
        (df["neutral"] == "")
        & ~df["is_pit_out_lap"].fillna(False).astype(bool)
        & ~df["pit_in"]
        & (df["lap_number"] > 1)
        & df["lap_duration"].notna()
    )
    corr = df["lap_duration"] + FUEL_S_PER_LAP * df["lap_number"]
    corr = corr.where(clean)
    key = [df["session_key"], df["driver_number"], df["stint"]]
    best = corr.groupby(key).cummin()
    delta = (corr - best).groupby(key).ffill()

    slopes = np.full(len(df), np.nan)
    for _, idx in df.groupby(["session_key", "driver_number", "stint"]).indices.items():
        x = df["tyre_age"].to_numpy()[idx]
        y = corr.to_numpy()[idx]
        hist_x, hist_y = [], []
        for j, i in enumerate(idx):
            if not np.isnan(y[j]):
                hist_x.append(x[j])
                hist_y.append(y[j])
                hist_x, hist_y = hist_x[-5:], hist_y[-5:]
            if len(hist_x) >= 3 and np.ptp(hist_x) > 0:
                slopes[i] = np.polyfit(hist_x, hist_y, 1)[0]
    return pd.DataFrame({"pace_delta": delta.clip(-5, 10), "deg_slope": np.clip(slopes, -2, 2)}, index=df.index)


def add_features(df: pd.DataFrame, priors: pd.DataFrame | None = None) -> pd.DataFrame:
    df = df.sort_values(["session_key", "driver_number", "lap_number"]).reset_index(drop=True)
    df["compound_code"] = df["compound"].map({c: i for i, c in enumerate(COMPOUNDS)}).fillna(-1).astype(int)
    # The two-dry-compound rule is lifted once wet tyres have been used. Only
    # what has happened so far counts: rain at lap 40 says nothing at lap 10.
    is_wet = df["compound"].isin(["INTERMEDIATE", "WET"]).astype(int)
    order = df.sort_values(["session_key", "lap_end_time"]).index
    wet_so_far = is_wet.loc[order].groupby(df.loc[order, "session_key"]).cummax().reindex(df.index)
    df["must_stop"] = ((df["dry_compounds_used"] < 2) & (wet_so_far == 0)).astype(int)
    df["race_frac"] = df["lap_number"] / df["race_laps"]
    for c in ("gap_ahead", "gap_behind"):
        df[c] = df[c].clip(0, 60)
    for c in ("ahead_pitted", "behind_pitted"):
        df[c] = df[c].astype(int)

    df["neutral_now"] = df["neutral"].map({"": 0, "VSC": 1, "SC": 2, "RED": 3}).fillna(0).astype(int)
    prev = df.groupby(["session_key", "driver_number"])["neutral_now"].shift(1).fillna(0)
    df["neutral_new"] = ((df["neutral_now"] > 0) & (prev == 0)).astype(int)
    df["rainfall"] = df["rainfall"].fillna(0)

    df = df.join(_pace(df))

    pri = circuit_priors(df) if priors is None else priors
    df = df.merge(pri, on=["session_key", "compound"], how="left")
    df["age_vs_prior"] = df["tyre_age"] / df["prior_stint_len"]
    df = df.sort_values(["session_key", "driver_number", "lap_number"]).reset_index(drop=True)
    df["stop_kind"] = stop_kinds(df)
    df["next_stop_kind"] = _next_stop_kind(df)
    return df


WET = {"INTERMEDIATE", "WET"}
EARLY_FRACTION = 0.6
STOP_KINDS = ["safety_car", "weather", "early", "planned"]


def stop_kinds(df: pd.DataFrame) -> pd.Series:
    """Why each stop happened, as far as timing data can tell (on in-lap rows;
    empty elsewhere). Used to slice the evaluation, never as a feature.

    safety_car  the in-lap ran under SC, VSC or a red flag
    weather     onto or off intermediates/wets
    early       the stint was under 60% of its usual length at this circuit:
                damage, a puncture, an undercut gamble
    planned     everything else
    """
    df = df.sort_values(["session_key", "driver_number", "lap_number"])
    nxt = df.groupby(["session_key", "driver_number"])["compound"].shift(-1)
    kind = pd.Series("", index=df.index, dtype=object)
    stop = df["pit_in"].astype(bool)
    kind[stop] = "planned"
    kind[stop & (df["age_vs_prior"] < EARLY_FRACTION)] = "early"
    kind[stop & (df["compound"].isin(WET) | nxt.isin(WET))] = "weather"
    kind[stop & (df["neutral"] != "")] = "safety_car"
    return kind.reindex(df.index)


def _next_stop_kind(df: pd.DataFrame) -> pd.Series:
    """For rows with y, the kind of the first stop in the label window."""
    from pitstrat.build import HORIZON

    g = df.groupby(["session_key", "driver_number"])["stop_kind"]
    out = pd.Series("", index=df.index, dtype=object)
    for k in range(HORIZON, 0, -1):  # nearest stop wins, so fill it last
        s = g.shift(-k).fillna("")
        out = out.where(s == "", s)
    return out.where(df["y"].astype(bool), "")


def model_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows we score: the car is still running and there are laps left to pit on."""
    return df[(df["laps_left"] >= 1)].copy()
