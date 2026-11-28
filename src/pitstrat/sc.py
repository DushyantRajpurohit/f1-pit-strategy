"""The safety-car call: when a safety car or VSC comes out, does a driver take
the cheap stop?

One decision per driver per deployment. The 3-lap model can't call these
stops ahead of time (nobody knows a crash is coming), so this asks the
question a strategist actually faces at that moment, using only what was
known when the message went out:

    the state at the end of the driver's last completed lap, the kind of
    neutralisation, and how far round the current lap the driver already is.

Label: the driver pits on the lap in progress or the next one.
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from pitstrat.fetch import RAW

MERGE_S = 300  # a VSC upgraded to an SC within 5 minutes is one decision

SC_FEATURES = [
    "sc_type",
    "lap_progress",
    "tyre_age",
    "compound_code",
    "age_vs_prior",
    "prior_stint_len",
    "must_stop",
    "dry_compounds_used",
    "stint",
    "laps_left",
    "race_frac",
    "position",
    "gap_ahead",
    "gap_behind",
    "pace_delta",
    "deg_slope",
    "rainfall",
]

SC_PARAMS = dict(
    objective="binary",
    learning_rate=0.03,
    num_leaves=7,
    min_child_samples=20,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=5.0,
    verbose=-1,
    seed=7,
)
SC_ROUNDS = 300


def deployments(session_key: int) -> list[tuple[pd.Timestamp, int]]:
    """(time, 1 for VSC / 2 for SC) per neutralisation, upgrades merged."""
    path = RAW / "race_control" / f"{session_key}.json"
    if not path.exists():
        return []
    out: list[list] = []
    for r in sorted(json.loads(path.read_text(encoding="utf-8")), key=lambda r: r["date"]):
        msg = (r.get("message") or "").upper()
        if "VIRTUAL SAFETY CAR DEPLOYED" in msg or "VSC DEPLOYED" in msg:  # 2026 wording
            kind = 1
        elif "SAFETY CAR DEPLOYED" in msg:
            kind = 2
        else:
            continue
        t = pd.Timestamp(r["date"])
        if t.tzinfo is None:
            t = t.tz_localize("UTC")
        if out and (t - out[-1][0]).total_seconds() < MERGE_S:
            out[-1][1] = max(out[-1][1], kind)
        else:
            out.append([t, kind])
    return [(t, k) for t, k in out]


def decision_rows(feat: pd.DataFrame) -> pd.DataFrame:
    """One row per (deployment, driver still running), from the feature table."""
    rows = []
    for sk, race in feat.groupby("session_key"):
        race = race.sort_values(["driver_number", "lap_number"])
        for n, (t, kind) in enumerate(deployments(sk)):
            # The lap each driver is on when the message goes out: the last
            # lap they started before it.
            started = race[race["date_start"] <= t]
            on_lap = started.loc[started.groupby("driver_number")["lap_number"].idxmax()]
            on_lap = on_lap[on_lap["lap_end_time"] > t]  # still running, not retired
            for _, cur in on_lap.iterrows():
                drv, lap = cur["driver_number"], cur["lap_number"]
                if lap < 2:
                    continue  # no completed lap to describe the state with
                d = race[race["driver_number"] == drv].set_index("lap_number")
                if lap - 1 not in d.index:
                    continue
                prev = d.loc[lap - 1].copy()
                if prev["laps_left"] < 2:
                    continue
                # How far round the lap the driver is, in units of their LAST
                # lap's time. The current lap's own time is not known yet, and
                # it would leak the answer: a lap with a stop is 20+ s longer.
                last_s = prev["lap_duration"] if pd.notna(prev["lap_duration"]) else 90.0
                prev["lap_progress"] = (t - cur["date_start"]).total_seconds() / max(last_s, 1.0)
                prev["sc_type"] = kind
                prev["boxed"] = bool(d["pit_in"].reindex([lap, lap + 1]).fillna(False).any())
                prev["deploy_lap"] = lap
                prev["lap_number"] = lap - 1  # the lap whose state the row holds
                prev["deploy_id"] = f"{sk}-{n}"
                prev["driver_number"] = drv
                rows.append(prev)
    return pd.DataFrame(rows).reset_index(drop=True)


def _rule_x(d: pd.DataFrame) -> np.ndarray:
    return np.column_stack(
        [d["age_vs_prior"].fillna(1.0).clip(0, 3), d["must_stop"], d["laps_left"].clip(upper=40)]
    )


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    y = train["boxed"].astype(int)
    lr = LogisticRegression(max_iter=1000).fit(_rule_x(train), y)
    booster = lgb.train(SC_PARAMS, lgb.Dataset(train[SC_FEATURES], y), num_boost_round=SC_ROUNDS)
    return {
        "rate": np.full(len(test), y.mean()),
        "tyre_rule": lr.predict_proba(_rule_x(test))[:, 1],
        "model": booster.predict(test[SC_FEATURES]),
    }
