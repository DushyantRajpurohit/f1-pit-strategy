import json

import pandas as pd
import pytest

from pitstrat import build


def test_stint_starts_uses_pit_laps_when_they_line_up():
    # /stints says stint 2 starts on lap 20, the in-lap (openf1#512).
    starts, src = build.stint_starts(2, [20], [21], [1, 20])
    assert starts == [1, 21]
    assert src == "pit"


def test_stint_starts_falls_back_when_pit_count_disagrees():
    # A drive-through adds a pit-lane visit without a tyre change.
    # Out-lap flags disagree too (a drive-through also makes an out-lap).
    starts, src = build.stint_starts(2, [12, 30], [13, 31], [1, 31])
    assert starts == [1, 31]
    assert src == "stints"


def test_stint_starts_uses_out_laps_when_pit_rows_missing():
    # Early-2023 races have no /pit rows; lap 1 out-lap = pit-lane start.
    assert build.stint_starts(3, [], [1, 15, 38], [1, 14, 37]) == ([1, 15, 38], "out_lap")


def test_stint_starts_no_stops():
    assert build.stint_starts(1, [], [], [1]) == ([1], "pit")


def _rc(lap, msg, flag=None, t=None):
    return {"lap_number": lap, "message": msg, "flag": flag, "date": t or f"2024-01-01T00:{lap:02d}:00"}


def test_neutralised_laps_sc_and_vsc():
    rc = [
        _rc(1, "GREEN LIGHT - PIT EXIT OPEN", "GREEN"),
        _rc(10, "SAFETY CAR DEPLOYED"),
        _rc(13, "SAFETY CAR IN THIS LAP"),
        _rc(30, "VIRTUAL SAFETY CAR DEPLOYED"),
        _rc(31, "VIRTUAL SAFETY CAR ENDING"),
    ]
    assert build.neutralised_laps(rc) == {10: "SC", 11: "SC", 12: "SC", 13: "SC", 30: "VSC", 31: "VSC"}


def test_neutralised_laps_vsc_upgraded_to_sc():
    rc = [
        _rc(5, "VIRTUAL SAFETY CAR DEPLOYED"),
        _rc(6, "SAFETY CAR DEPLOYED"),
        _rc(8, "SAFETY CAR IN THIS LAP"),
    ]
    assert build.neutralised_laps(rc) == {5: "VSC", 6: "SC", 7: "SC", 8: "SC"}


def test_neutralised_laps_red_flag_until_green():
    # Suzuka 2024: red flag on lap 1, standing restart on lap 2. A green
    # "pit exit open" light under the red flag must not end it.
    rc = [
        _rc(1, "RED FLAG", "RED", "2024-01-01T00:01:00"),
        _rc(1, "GREEN LIGHT - PIT EXIT OPEN", "GREEN", "2024-01-01T00:02:00"),
        _rc(2, "TRACK CLEAR", "CLEAR", "2024-01-01T00:20:00"),
        _rc(2, "SESSION STARTED", None, "2024-01-01T00:21:00"),
        _rc(9, "VIRTUAL SAFETY CAR DEPLOYED", None, "2024-01-01T00:40:00"),
    ]
    out = build.neutralised_laps(rc)
    assert out[1] == "RED" and out[2] == "RED" and 3 not in out


@pytest.fixture
def tiny_race(tmp_path, monkeypatch):
    """Two drivers, 8 laps. Driver 1 pits on lap 4 (SOFT -> HARD); driver 2 never pits."""
    monkeypatch.setattr(build, "RAW", tmp_path)
    t0 = pd.Timestamp("2024-03-02T15:00:00Z")
    laps = []
    for drv, offset in ((1, 0.0), (2, 1.5)):
        for lap in range(1, 9):
            start = t0 + pd.Timedelta(seconds=90 * (lap - 1) + offset + (25 if drv == 1 and lap > 4 else 0))
            laps.append(
                {
                    "driver_number": drv,
                    "lap_number": lap,
                    "date_start": start.isoformat(),
                    "lap_duration": 90.0,
                    "is_pit_out_lap": drv == 1 and lap == 5,
                }
            )
    data = {
        "laps": laps,
        "pit": [{"driver_number": 1, "lap_number": 4}],
        # The off-by-one /stints range from openf1#512: stint 2 "starts" on the in-lap.
        "stints": [
            {"driver_number": 1, "stint_number": 1, "lap_start": 1, "lap_end": 4, "compound": "SOFT", "tyre_age_at_start": 0},
            {"driver_number": 1, "stint_number": 2, "lap_start": 4, "lap_end": 8, "compound": "HARD", "tyre_age_at_start": 0},
            {"driver_number": 2, "stint_number": 1, "lap_start": 1, "lap_end": 8, "compound": "MEDIUM", "tyre_age_at_start": 3},
        ],
        "weather": [{"date": t0.isoformat(), "track_temperature": 30.0, "rainfall": 0}],
        "session_result": [{"driver_number": 1, "number_of_laps": 8}, {"driver_number": 2, "number_of_laps": 8}],
        "drivers": [
            {"driver_number": 1, "name_acronym": "AAA", "team_name": "A"},
            {"driver_number": 2, "name_acronym": "BBB", "team_name": "B"},
        ],
        "race_control": [],
    }
    for ep, rows in data.items():
        (tmp_path / ep).mkdir()
        (tmp_path / ep / "1.json").write_text(json.dumps(rows))
    session = {"session_key": 1, "date_start": "2024-03-02T15:00:00", "circuit_short_name": "Test"}
    return build.build_race(session).set_index(["driver_number", "lap_number"])


def test_build_race_stints_and_tyre_age(tiny_race):
    d1 = tiny_race.loc[1]
    assert d1.loc[4, "compound"] == "SOFT" and d1.loc[4, "tyre_age"] == 4
    assert d1.loc[5, "compound"] == "HARD" and d1.loc[5, "tyre_age"] == 1
    assert d1.loc[4, "dry_compounds_used"] == 1 and d1.loc[5, "dry_compounds_used"] == 2
    # Used tyres carry their age in.
    assert tiny_race.loc[(2, 1), "tyre_age"] == 4


def test_build_race_label_looks_ahead_only(tiny_race):
    y = tiny_race.loc[1, "y"]
    # Pit on lap 4: laps 1-3 see it within 3 laps; lap 4 itself does not count.
    assert y.loc[[1, 2, 3]].all()
    assert not y.loc[[4, 5, 6, 7, 8]].any()
    assert not tiny_race.loc[2, "y"].any()
    assert tiny_race.loc[(1, 1), "laps_to_pit"] == 3


def test_build_race_gaps_in_seconds(tiny_race):
    assert tiny_race.loc[(2, 3), "gap_ahead"] == pytest.approx(1.5)


def test_build_race_positions_after_stop(tiny_race):
    # Driver 1 loses 25 s in the pits on lap 4, so finishes lap 4 behind driver 2.
    assert tiny_race.loc[(1, 3), "position"] == 1
    assert tiny_race.loc[(1, 4), "position"] == 2
    assert tiny_race.loc[(2, 4), "ahead_pitted"] == False  # noqa: E712
    assert tiny_race.loc[(2, 4), "behind_pitted"] == True  # noqa: E712


def test_neutralised_laps_2026_vsc_wording():
    rc = [_rc(12, "VSC DEPLOYED"), _rc(13, "VSC ENDING")]
    assert build.neutralised_laps(rc) == {12: "VSC", 13: "VSC"}
