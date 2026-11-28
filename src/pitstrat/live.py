"""Live pit calls, committed to git as they are made.

    python -m pitstrat.live train
        Fit both models on every race in data/processed (2023 to now) with the
        settings fixed on 2025, and save them to models/. Commit them BEFORE
        the session: the git history then shows the models didn't change.

    python -m pitstrat.live run --raw DIR --session-key 11428 --circuit Lusail
                                --date 2026-11-29 --race-laps 57 --out live/2026-qatar-race [--push]
        Reads the OpenF1-shaped JSON that live/convert.py keeps writing to DIR.
        Every time a driver completes a lap: P(pits on one of the next 3 laps).
        Every time a safety car or VSC comes out: P(this driver boxes now).
        Rows are appended to predictions.csv / sc_calls.csv in --out and, with
        --push, committed and pushed, so each call has a public timestamp from
        before the outcome.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from pitstrat import build, features, sc
from pitstrat.evaluate import LGB_PARAMS, N_ROUNDS

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"

PUBLISH_DELAY_S = build.KNOWN_AFTER_S  # must match what the training features assumed
COMMIT_EVERY_S = 45  # batch lap predictions; safety-car calls go out at once
RETIRED_AFTER_LAPS = 2.5  # no line crossing for this many lap-times: not running


# --- training ---------------------------------------------------------------


def train() -> None:
    feat = pd.read_parquet(build.PROCESSED / "features.parquet")
    three = lgb.train(LGB_PARAMS, lgb.Dataset(feat[features.FEATURES], feat["y"].astype(int)), N_ROUNDS)
    ev = sc.decision_rows(feat)
    box = lgb.train(sc.SC_PARAMS, lgb.Dataset(ev[sc.SC_FEATURES], ev["boxed"].astype(int)), sc.SC_ROUNDS)

    threshold = json.loads((ROOT / "results" / "2026_test.json").read_text())["three_lap"]["threshold"]
    MODELS.mkdir(exist_ok=True)
    three.save_model(str(MODELS / "three_lap.txt"))
    box.save_model(str(MODELS / "safety_car.txt"))
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "races": int(feat["session_key"].nunique()),
        "first_race": str(feat["date"].min()),
        "last_race": str(feat["date"].max()),
        "driver_laps": int(len(feat)),
        "safety_car_decisions": int(len(ev)),
        "three_lap_threshold": threshold,
        "threshold_note": "chosen on 2025 at 1 missed stop = 4 false-alarm laps; not re-tuned",
        "features": features.FEATURES,
        "sc_features": sc.SC_FEATURES,
    }
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


# --- live -------------------------------------------------------------------


def _append(path: Path, rows: list[dict]) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=60)


def commit_and_push(out: Path, message: str, push: bool) -> None:
    # Commit only the output folder (pathspec), never anything else that
    # happens to be staged in the working copy.
    _git("add", "--", str(out))
    trailer = "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
    r = _git("commit", "-q", "-m", message + trailer, "--", str(out))
    if r.returncode != 0 and "nothing to commit" not in r.stdout + r.stderr:
        print("  commit failed:", r.stderr.strip()[:200])
        return
    if push:
        r = _git("push", "-q")
        print("  pushed" if r.returncode == 0 else f"  push failed (will retry): {r.stderr.strip()[:200]}")


def sc_rows_live(feat: pd.DataFrame, t: pd.Timestamp, kind: int) -> pd.DataFrame:
    """Safety-car decision rows from what is known at time t: each running
    driver's last completed lap, and how far round the next one they are."""
    done = feat[feat["lap_end_time"] <= t]
    if done.empty:
        return done
    last = done.loc[done.groupby("driver_number")["lap_number"].idxmax()].copy()
    lap_s = last["lap_duration"].fillna(90.0).clip(lower=1.0)
    since = (t - last["lap_end_time"]).dt.total_seconds()
    last = last[(since < RETIRED_AFTER_LAPS * lap_s) & (last["laps_left"] >= 2)]
    last["lap_progress"] = since.loc[last.index] / lap_s.loc[last.index]
    last["sc_type"] = kind
    last["deploy_lap"] = last["lap_number"] + 1
    return last


def _status_md(out: Path, meta: dict, latest: pd.DataFrame, threshold: float, sc_last: list[dict]) -> None:
    lines = [
        f"# Live: {out.name}",
        "",
        f"Updated {_now()} UTC. Model trained on {meta['races']} races up to {meta['last_race']}, "
        f"frozen before the session (see models/meta.json and the git history).",
        "",
        f"**ALARM** = P(pits on one of the next 3 laps) ≥ {threshold:.2f}.",
        "",
        "| Pos | Driver | Lap | Tyre | Age | P(pit in 3) | |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in latest.sort_values("position").iterrows():
        flag = "**ALARM**" if r["p"] >= threshold else ""
        lines.append(
            f"| {int(r['position'])} | {r.get('driver') or int(r['driver_number'])} | {int(r['lap_number'])} | "
            f"{r['compound']} | {int(r['tyre_age'])} | {r['p']:.2f} | {flag} |"
        )
    if sc_last:
        lines += ["", "## Latest safety-car call", ""]
        lines += ["| Driver | P(box) | Call |", "|---|---|---|"]
        for r in sorted(sc_last, key=lambda r: -r["p_box"]):
            lines.append(f"| {r['driver']} | {r['p_box']:.2f} | {'BOX' if r['p_box'] >= 0.5 else 'stay out'} |")
    (out / "status.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args) -> None:
    raw = Path(args.raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    build.RAW = raw
    sc.RAW = raw

    three = lgb.Booster(model_file=str(MODELS / "three_lap.txt"))
    box = lgb.Booster(model_file=str(MODELS / "safety_car.txt"))
    meta = json.loads((MODELS / "meta.json").read_text())
    threshold = float(meta["three_lap_threshold"])

    history = pd.read_parquet(build.PROCESSED / "laps.parquet")
    session = {"session_key": args.session_key, "date_start": args.date, "circuit_short_name": args.circuit}
    priors = features.priors_for(history, args.session_key, args.date, args.circuit)
    print("circuit priors:", priors.set_index("compound")["prior_stint_len"].dropna().round(1).to_dict())

    pred_path, sc_path = out / "predictions.csv", out / "sc_calls.csv"
    published = set()
    if pred_path.exists():
        p = pd.read_csv(pred_path)
        published = set(zip(p["driver_number"], p["lap_number"]))
    sc_done = set(pd.read_csv(sc_path)["deploy_time"]) if sc_path.exists() else set()

    pending_commit, last_commit, sc_last = False, 0.0, []
    while True:
        try:
            status = json.loads((raw / "_status.json").read_text())
        except (FileNotFoundError, PermissionError, json.JSONDecodeError):
            time.sleep(args.interval)
            continue
        data_now = pd.Timestamp(status["last_message"]) if status.get("last_message") else None
        try:
            df = build.build_race(session, race_laps=args.race_laps) if data_now is not None else pd.DataFrame()
        except (PermissionError, json.JSONDecodeError, KeyError) as e:
            # A snapshot mid-swap, or a collection with no rows yet.
            print("  snapshot not ready:", type(e).__name__, e)
            df = pd.DataFrame()
        if df.empty:
            time.sleep(args.interval)
            continue
        feat = features.add_features(df, priors=priors)
        feat = feat[feat["laps_left"] >= 1]

        latest = feat.loc[feat.groupby("driver_number")["lap_number"].idxmax()].copy()
        latest["p"] = three.predict(latest[features.FEATURES])
        ready = latest[
            ((data_now - latest["lap_end_time"]).dt.total_seconds() >= PUBLISH_DELAY_S)
            & ~pd.Series(list(zip(latest["driver_number"], latest["lap_number"])), index=latest.index).isin(published)
        ]
        if len(ready):
            rows = [
                {
                    "published_at": _now(),
                    "data_time": data_now.isoformat(),
                    "driver_number": int(r["driver_number"]),
                    "driver": r.get("driver") or "",
                    "lap_number": int(r["lap_number"]),
                    "lap_end_time": r["lap_end_time"].isoformat(),
                    "position": int(r["position"]),
                    "compound": r["compound"],
                    "tyre_age": int(r["tyre_age"]),
                    "neutral": r["neutral"],
                    "p_pit_3": round(float(r["p"]), 4),
                    "alarm": bool(r["p"] >= threshold),
                }
                for _, r in ready.iterrows()
            ]
            _append(pred_path, rows)
            published |= {(x["driver_number"], x["lap_number"]) for x in rows}
            pending_commit = True
            alarms = [f"{x['driver']}({x['p_pit_3']:.2f})" for x in rows if x["alarm"]]
            print(f"{data_now:%H:%M:%S} {len(rows)} predictions, alarms: {' '.join(alarms) or '-'}")

        new_sc = False
        for t, kind in sc.deployments(args.session_key):
            key = t.isoformat()
            if key in sc_done:
                continue
            rows_df = sc_rows_live(feat, t, kind)
            sc_done.add(key)
            if rows_df.empty:
                continue
            p = box.predict(rows_df[sc.SC_FEATURES])
            sc_last = [
                {
                    "published_at": _now(),
                    "deploy_time": key,
                    "kind": "SC" if kind == 2 else "VSC",
                    "driver_number": int(r["driver_number"]),
                    "driver": r.get("driver") or "",
                    "last_completed_lap": int(r["lap_number"]),
                    "lap_progress": round(float(r["lap_progress"]), 3),
                    "compound": r["compound"],
                    "tyre_age": int(r["tyre_age"]),
                    "p_box": round(float(pi), 4),
                }
                for (_, r), pi in zip(rows_df.iterrows(), p)
            ]
            _append(sc_path, sc_last)
            boxes = [f"{x['driver']}({x['p_box']:.2f})" for x in sc_last if x["p_box"] >= 0.5]
            print(f"{'SC' if kind == 2 else 'VSC'} at {t:%H:%M:%S}: box -> {' '.join(boxes) or 'nobody'}")
            new_sc = True

        if pending_commit or new_sc:
            _status_md(out, meta, latest, threshold, sc_last)
        if args.commit and (new_sc or (pending_commit and time.time() - last_commit >= COMMIT_EVERY_S)):
            lead_lap = int(latest["lap_number"].max())
            msg = f"{out.name}: {'safety-car call, ' if new_sc else ''}predictions to lap {lead_lap}"
            commit_and_push(out, msg, args.push)
            pending_commit, last_commit = False, time.time()
        time.sleep(args.interval)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train")
    r = sub.add_parser("run")
    r.add_argument("--raw", required=True)
    r.add_argument("--session-key", type=int, required=True)
    r.add_argument("--circuit", required=True)
    r.add_argument("--date", required=True, help="session date, YYYY-MM-DD")
    r.add_argument("--race-laps", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--interval", type=float, default=5.0)
    r.add_argument("--commit", action="store_true", help="git-commit the output folder as predictions are made")
    r.add_argument("--push", action="store_true", help="also push each commit (implies --commit)")
    args = ap.parse_args()
    if getattr(args, "push", False):
        args.commit = True
    if args.cmd == "train":
        train()
    else:
        run(args)


if __name__ == "__main__":
    main()
