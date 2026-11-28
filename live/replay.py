"""Rehearse the live loop on a finished race from the REST cache.

Writes OpenF1-shaped snapshots of SESSION_KEY into OUT_DIR as if the race
were running, advancing the clock SPEED times faster than real time: only
rows whose timestamps are in the past are written, and a lap still being
driven has no lap time yet. Point `pitstrat.live run --raw OUT_DIR` at it.

    .venv\\Scripts\\python live\\replay.py 11420 live\\_replay\\raw --speed 60
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import pandas as pd

from pitstrat.fetch import RAW


def _load(ep: str, sk: int) -> list[dict]:
    return json.loads((RAW / ep / f"{sk}.json").read_text(encoding="utf-8"))


def _write(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows), encoding="utf-8")
    # On Windows the swap fails while a reader has the file open; retry.
    for _ in range(50):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(tmp, path)


def _t(s: str) -> pd.Timestamp:
    return pd.Timestamp(s)


def snapshot(sk: int, data: dict, now: pd.Timestamp) -> dict[str, list]:
    laps = []
    for r in data["laps"]:
        if not r.get("date_start") or _t(r["date_start"]) > now:
            continue
        r = dict(r)
        if r.get("lap_duration") and _t(r["date_start"]) + timedelta(seconds=r["lap_duration"]) > now:
            r["lap_duration"] = None
        laps.append(r)
    started = {(r["driver_number"], r["lap_number"]): _t(r["date_start"]) for r in laps}
    stints = []
    for r in data["stints"]:
        lap = r["lap_start"] if r["stint_number"] > 1 else 1
        t0 = started.get((r["driver_number"], lap))
        if t0 is not None:
            stints.append(r)
    timed = lambda ep: [r for r in data[ep] if r.get("date") and _t(r["date"]) <= now]  # noqa: E731
    return {
        "laps": laps,
        "stints": stints,
        "pit": timed("pit"),
        "race_control": timed("race_control"),
        "weather": timed("weather"),
        "drivers": data["drivers"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("session_key", type=int)
    ap.add_argument("out")
    ap.add_argument("--speed", type=float, default=60.0)
    ap.add_argument("--step", type=float, default=1.0, help="wall-clock seconds between snapshots")
    args = ap.parse_args()

    sk, out = args.session_key, Path(args.out)
    data = {ep: _load(ep, sk) for ep in ("laps", "stints", "pit", "race_control", "weather", "drivers")}
    starts = [_t(r["date_start"]) for r in data["laps"] if r.get("date_start")]
    now, end = min(starts) - timedelta(seconds=60), max(starts) + timedelta(seconds=180)
    while now <= end:
        for ep, rows in snapshot(sk, data, now).items():
            _write(out / ep / f"{sk}.json", rows)
        _write(out / "_status.json", {"last_message": now.isoformat()})
        time.sleep(args.step)
        now += timedelta(seconds=args.step * args.speed)
    print("replay finished at", now)


if __name__ == "__main__":
    main()
