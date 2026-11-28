"""Turn cached OpenF1 race data into one row per (race, driver, lap).

Each row describes the state at the END of lap L, using only what was known
then, plus the label: does the driver come into the pits on any of laps
L+1 .. L+HORIZON?

    python -m pitstrat.build
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pitstrat.fetch import RAW

PROCESSED = RAW.parent / "processed"
HORIZON = 3
DRY = {"SOFT", "MEDIUM", "HARD"}


def _load(endpoint: str, key) -> list[dict]:
    path = RAW / endpoint / f"{key}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


# --- stints ---------------------------------------------------------------


def stint_starts(
    n_stints: int,
    pit_laps: list[int],
    out_laps: list[int],
    counted_starts: list[int],
) -> tuple[list[int], str]:
    """First lap of each stint, and which source it came from.

    OpenF1's /stints lap ranges can be off by a lap around pit stops
    (br-g/openf1#511, #512): the new stint can start on the in-lap. A pit
    stop on lap P means the new tyres start on lap P+1, so we prefer, in
    order, the first source that has exactly one entry per stint change:

    1. /pit in-laps (missing for the first races of 2023),
    2. the laps' is_pit_out_lap flags (lap 1 excluded: pit-lane starts),
    3. /stints' own ranges (drive-throughs, tyre changes under a red flag).
    """
    if n_stints >= 1:
        pits = sorted(set(pit_laps))
        if len(pits) == n_stints - 1:
            return [1] + [p + 1 for p in pits], "pit"
        outs = sorted({l for l in out_laps if l > 1})
        if len(outs) == n_stints - 1:
            return [1] + outs, "out_lap"
    return counted_starts, "stints"


# --- race control ---------------------------------------------------------


def neutralised_laps(race_control: list[dict]) -> dict[int, str]:
    """Lap -> "SC" / "VSC" / "RED" for laps run under neutralisation."""
    events = sorted(
        (r for r in race_control if r.get("lap_number") is not None),
        key=lambda r: r["date"],
    )
    out: dict[int, str] = {}
    status: str | None = None
    start = 0

    def close(end: int) -> None:
        # A stronger state already recorded on a lap wins (SC over VSC).
        rank = {"VSC": 1, "SC": 2, "RED": 3}
        for lap in range(start, end + 1):
            if rank[status] > rank.get(out.get(lap, ""), 0):
                out[lap] = status

    for r in events:
        msg = (r.get("message") or "").upper()
        lap = int(r["lap_number"])
        # Race control wrote "VIRTUAL SAFETY CAR DEPLOYED" until 2025 and
        # "VSC DEPLOYED" in 2026.
        if "VIRTUAL SAFETY CAR DEPLOYED" in msg or "VSC DEPLOYED" in msg:
            new = "VSC"
        elif "SAFETY CAR DEPLOYED" in msg:
            new = "SC"
        elif "RED FLAG" in msg or r.get("flag") == "RED":
            new = "RED"
        elif (
            "ENDING" in msg
            or "IN THIS LAP" in msg
            or (status == "RED" and ("SESSION STARTED" in msg or "SESSION RESUMED" in msg or msg == "TRACK CLEAR"))
        ):
            if status:
                close(lap)
            status = None
            continue
        else:
            continue
        if status:
            close(lap)
        status, start = new, lap
    if status:
        close(start)
    return out


# --- per race -------------------------------------------------------------


def build_race(session: dict) -> pd.DataFrame:
    sk = session["session_key"]
    laps = pd.DataFrame(_load("laps", sk))
    if laps.empty:
        return pd.DataFrame()
    laps = laps[["driver_number", "lap_number", "date_start", "lap_duration", "is_pit_out_lap"]].copy()
    laps["date_start"] = pd.to_datetime(laps["date_start"], format="ISO8601", utc=True)

    pit = pd.DataFrame(_load("pit", sk))
    stints = pd.DataFrame(_load("stints", sk))
    weather = pd.DataFrame(_load("weather", sk))
    results = pd.DataFrame(_load("session_result", sk))
    drivers = pd.DataFrame(_load("drivers", sk))
    neutral = neutralised_laps(_load("race_control", sk))

    race_laps = int(results["number_of_laps"].max()) if not results.empty else int(laps["lap_number"].max())

    rows = []
    stint_source = {}
    for drv, dl in laps.groupby("driver_number"):
        dl = dl.sort_values("lap_number").reset_index(drop=True)
        ds = stints[stints["driver_number"] == drv].sort_values("stint_number") if not stints.empty else pd.DataFrame()
        dp = pit[pit["driver_number"] == drv]["lap_number"].dropna().astype(int).tolist() if not pit.empty else []
        outs = dl.loc[dl["is_pit_out_lap"].fillna(False).astype(bool), "lap_number"].astype(int).tolist()
        if ds.empty:
            continue
        starts, src = stint_starts(len(ds), dp, outs, ds["lap_start"].astype(int).tolist())
        stint_source[drv] = src
        compounds = ds["compound"].fillna("UNKNOWN").tolist()
        age0 = ds["tyre_age_at_start"].fillna(0).astype(int).tolist()

        idx = np.searchsorted(starts, dl["lap_number"].to_numpy(), side="right") - 1
        idx = np.clip(idx, 0, len(starts) - 1)
        dl["stint"] = idx + 1
        dl["compound"] = [compounds[i] for i in idx]
        dl["tyre_age"] = [age0[i] + (lap - starts[i]) + 1 for i, lap in zip(idx, dl["lap_number"])]
        # In-laps of tyre-change stops, from whichever source set the stints.
        dl["pit_in"] = dl["lap_number"].isin([s - 1 for s in starts[1:]])
        dl["dry_compounds_used"] = [len({c for c in compounds[: i + 1] if c in DRY}) for i in idx]
        dl["driver_number"] = drv
        rows.append(dl)

    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)

    # Order on track at the end of lap L = order of crossing the line to
    # start lap L+1 (equal lap counts only; the next lap's date_start is the
    # moment lap L ends).
    df = df.sort_values(["driver_number", "lap_number"])
    df["lap_end_time"] = df.groupby("driver_number")["date_start"].shift(-1)
    fallback = df["date_start"] + pd.to_timedelta(df["lap_duration"], unit="s")
    df["lap_end_time"] = df["lap_end_time"].fillna(fallback)
    df = df.dropna(subset=["lap_end_time"])
    df["position"] = df.groupby("lap_number")["lap_end_time"].rank(method="first").astype(int)
    df = df.sort_values(["lap_number", "position"])
    t = (df["lap_end_time"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    df["gap_ahead"] = t - t.groupby(df["lap_number"]).shift(1)
    df["gap_behind"] = t.groupby(df["lap_number"]).shift(-1) - t

    # Did the car directly ahead / behind / anyone within 3 places pit this lap?
    pit_by_pos = df.set_index(["lap_number", "position"])["pit_in"]
    ahead_key = list(zip(df["lap_number"], df["position"] - 1))
    behind_key = list(zip(df["lap_number"], df["position"] + 1))
    df["ahead_pitted"] = pit_by_pos.reindex(ahead_key).fillna(False).to_numpy().astype(bool)
    df["behind_pitted"] = pit_by_pos.reindex(behind_key).fillna(False).to_numpy().astype(bool)
    df["field_pitted"] = df.groupby("lap_number")["pit_in"].transform("sum") - df["pit_in"].astype(int)

    df["neutral"] = df["lap_number"].map(lambda l: neutral.get(l, ""))
    df["laps_left"] = race_laps - df["lap_number"]
    df["race_laps"] = race_laps

    # Weather: last reading at or before the end of the lap.
    if not weather.empty:
        w = weather[["date", "track_temperature", "rainfall"]].copy()
        w["date"] = pd.to_datetime(w["date"], format="ISO8601", utc=True)
        w = w.sort_values("date")
        df = df.sort_values("lap_end_time")
        df = pd.merge_asof(df, w, left_on="lap_end_time", right_on="date", direction="backward").drop(columns="date")
    else:
        df["track_temperature"] = np.nan
        df["rainfall"] = np.nan

    df = df.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)

    # Label: pits on one of the next HORIZON laps.
    g = df.groupby("driver_number")["pit_in"]
    future = [g.shift(-k) for k in range(1, HORIZON + 1)]
    df["y"] = pd.concat(future, axis=1).fillna(False).astype(bool).any(axis=1)
    df["laps_to_pit"] = _laps_to_next_pit(df)

    meta = {
        "session_key": sk,
        "year": int(session["date_start"][:4]),
        "date": session["date_start"][:10],
        "circuit": session["circuit_short_name"],
    }
    for k, v in meta.items():
        df[k] = v
    df["stint_source"] = df["driver_number"].map(stint_source)
    if not drivers.empty:
        df["driver"] = df["driver_number"].map(drivers.set_index("driver_number")["name_acronym"])
        df["team"] = df["driver_number"].map(drivers.set_index("driver_number")["team_name"])
    return df


def _laps_to_next_pit(df: pd.DataFrame) -> pd.Series:
    out = pd.Series(np.nan, index=df.index)
    for _, d in df.groupby("driver_number"):
        nxt = np.nan
        for i in reversed(d.index):
            out[i] = nxt - df.at[i, "lap_number"] if not np.isnan(nxt) else np.nan
            if df.at[i, "pit_in"]:
                nxt = df.at[i, "lap_number"]
    return out


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    frames = []
    for f in sorted((RAW / "sessions").glob("races_*.json")):
        for s in json.loads(f.read_text(encoding="utf-8")):
            if not (RAW / "laps" / f"{s['session_key']}.json").exists():
                continue
            d = build_race(s)
            if d.empty:
                print(f"skip {s['session_key']} {s['circuit_short_name']}: no laps")
                continue
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(PROCESSED / "laps.parquet", index=False)
    print(f"{len(df):,} driver-laps from {df['session_key'].nunique()} races -> {PROCESSED / 'laps.parquet'}")


if __name__ == "__main__":
    main()
