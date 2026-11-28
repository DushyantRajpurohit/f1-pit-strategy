import json

import numpy as np
import pandas as pd

from pitstrat import evaluate, features, sc


def test_stop_kinds_priority():
    d = pd.DataFrame(
        {
            "session_key": 1,
            "driver_number": 1,
            "lap_number": [1, 2, 3, 4, 5, 6, 7, 8],
            "pit_in": [False, True, False, True, False, True, False, True],
            "compound": ["SOFT", "SOFT", "INTERMEDIATE", "INTERMEDIATE", "MEDIUM", "MEDIUM", "HARD", "HARD"],
            "neutral": ["", "", "", "", "", "SC", "", ""],
            "age_vs_prior": [0.1, 0.2, 0.5, 0.5, 0.3, 0.9, 1.0, 1.1],
        }
    )
    k = features.stop_kinds(d)
    # lap 2: onto inters; lap 4: off inters; lap 6: under SC; lap 8: normal.
    assert k.tolist() == ["", "weather", "", "weather", "", "safety_car", "", "planned"]
    d.loc[[2, 3], "compound"] = "MEDIUM"
    d.loc[1, "compound"] = "MEDIUM"
    assert features.stop_kinds(d)[1] == "early"


def test_deployments_merge_vsc_upgrade(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "RAW", tmp_path)
    (tmp_path / "race_control").mkdir()
    msgs = [
        {"date": "2025-01-01T14:10:00+00:00", "message": "VIRTUAL SAFETY CAR DEPLOYED"},
        {"date": "2025-01-01T14:11:30+00:00", "message": "SAFETY CAR DEPLOYED"},
        {"date": "2025-01-01T14:40:00+00:00", "message": "VIRTUAL SAFETY CAR DEPLOYED"},
        {"date": "2025-01-01T14:41:00+00:00", "message": "VIRTUAL SAFETY CAR ENDING"},
    ]
    (tmp_path / "race_control" / "1.json").write_text(json.dumps(msgs))
    out = sc.deployments(1)
    assert [k for _, k in out] == [2, 1]


def _race(t0):
    rows = []
    for drv, retire_after in ((1, None), (2, 3)):
        for lap in range(1, 8):
            if retire_after and lap > retire_after:
                break
            start = t0 + pd.Timedelta(seconds=100 * (lap - 1))
            rows.append(
                {
                    "session_key": 1,
                    "year": 2025,
                    "driver_number": drv,
                    "lap_number": lap,
                    "date_start": start,
                    # driver 1 boxes on lap 5: that lap is 25 s longer
                    "lap_end_time": start + pd.Timedelta(seconds=125 if (drv == 1 and lap == 5) else 100),
                    "lap_duration": 100.0,
                    "pit_in": drv == 1 and lap == 5,
                    "laps_left": 10 - lap,
                }
            )
    return pd.DataFrame(rows)


def test_decision_rows_use_known_state_only(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "RAW", tmp_path)
    (tmp_path / "race_control").mkdir()
    t0 = pd.Timestamp("2025-01-01T14:00:00Z")
    deploy = t0 + pd.Timedelta(seconds=430)  # 30 s into lap 5
    (tmp_path / "race_control" / "1.json").write_text(
        json.dumps([{"date": deploy.isoformat(), "message": "SAFETY CAR DEPLOYED"}])
    )
    ev = sc.decision_rows(_race(t0))
    # Driver 2 retired on lap 3: no decision for them.
    assert ev["driver_number"].tolist() == [1]
    row = ev.iloc[0]
    assert row["deploy_lap"] == 5 and row["lap_number"] == 4  # state from lap 4
    assert bool(row["boxed"])
    # Progress uses the last lap's time (100 s), not the longer pit lap.
    assert np.isclose(row["lap_progress"], 0.3)


def test_cost_threshold_trades_misses_for_alarms():
    # One stop on lap 10. Calling it (p=0.3 on lap 7) also sets off three
    # false alarms on laps 4-6: worth it only if a miss costs more than 3.
    laps = np.arange(1, 13)
    d = pd.DataFrame(
        {
            "session_key": 1,
            "driver_number": 1,
            "lap_number": laps,
            "pit_in": laps == 10,
            "stop_kind": np.where(laps == 10, "planned", ""),
            "y": np.isin(laps, [7, 8, 9]),
        }
    )
    p = np.array([0.1, 0.1, 0.1, 0.3, 0.3, 0.3, 0.3, 0.2, 0.2, 0.1, 0.1, 0.1])
    cheap_misses = evaluate.cost_threshold(d, p, c_miss=0.5)
    dear_misses = evaluate.cost_threshold(d, p, c_miss=10)
    assert cheap_misses > 0.3  # let the stop go
    assert 0.1 < dear_misses <= 0.3  # call it, take the false alarms
