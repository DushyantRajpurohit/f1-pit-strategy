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


T0 = pd.Timestamp("2024-01-01T14:00:00Z")


def _rc(sec, msg, flag=None):
    return {"date": (T0 + pd.Timedelta(seconds=sec)).isoformat(), "message": msg, "flag": flag}


def _laps(n, lap_s=100.0, offset=0.0):
    """One driver's laps: lap k runs from offset + (k-1)*lap_s to offset + k*lap_s."""
    start = pd.Series([T0 + pd.Timedelta(seconds=offset + lap_s * k) for k in range(n)], index=range(1, n + 1))
    return start, start + pd.Timedelta(seconds=lap_s)


def _neutral(rc, n=40, offset=0.0):
    start, end = _laps(n, offset=offset)
    return {lap: k for lap, k in build.neutral_by_lap(start, end, build.neutral_periods(rc, 100.0)).items() if k}


def test_neutral_sc_and_vsc():
    rc = [
        _rc(0, "GREEN LIGHT - PIT EXIT OPEN", "GREEN"),
        _rc(950, "SAFETY CAR DEPLOYED"),  # during lap 10
        _rc(1250, "SAFETY CAR IN THIS LAP"),  # lap 13; neutral through lap 14
        _rc(2950, "VIRTUAL SAFETY CAR DEPLOYED"),  # lap 30
        _rc(3020, "VIRTUAL SAFETY CAR ENDING"),  # lap 31, +15 s
    ]
    assert _neutral(rc) == {10: "SC", 11: "SC", 12: "SC", 13: "SC", 14: "SC", 30: "VSC", 31: "VSC"}


def test_neutral_uses_each_drivers_own_lap():
    # The SC comes out 950 s in. A driver 60 s down the road finished their
    # lap 9 at 960 s, so for them it lands on lap 9, not lap 10 - and a
    # driver who finished lap 10 at 1000 s had it on lap 10.
    rc = [_rc(950, "SAFETY CAR DEPLOYED"), _rc(1250, "SAFETY CAR IN THIS LAP")]
    assert 9 not in _neutral(rc, offset=0.0) and _neutral(rc)[10] == "SC"
    assert _neutral(rc, offset=60.0)[9] == "SC"
    # The leak this fixes: a car whose lap 10 ended at 945 s, before the SC,
    # must not see it on lap 10 (lap-number logic said it did).
    early = _neutral(rc, offset=-55.0)
    assert 10 not in early and early[11] == "SC"


def test_neutral_vsc_upgraded_to_sc():
    rc = [_rc(450, "VIRTUAL SAFETY CAR DEPLOYED"), _rc(550, "SAFETY CAR DEPLOYED"), _rc(750, "SAFETY CAR IN THIS LAP")]
    assert _neutral(rc) == {5: "VSC", 6: "SC", 7: "SC", 8: "SC", 9: "SC"}


def test_neutral_red_flag_until_restart():
    # Suzuka 2024: red flag on lap 1, standing restart later. A green "pit
    # exit open" light under the red flag must not end it.
    rc = [
        _rc(60, "RED FLAG", "RED"),
        _rc(120, "GREEN LIGHT - PIT EXIT OPEN", "GREEN"),
        _rc(150, "TRACK CLEAR", "CLEAR"),
    ]
    assert _neutral(rc) == {1: "RED", 2: "RED"}


def test_neutral_2026_vsc_wording():
    rc = [_rc(1150, "VSC DEPLOYED"), _rc(1230, "VSC ENDING")]
    assert _neutral(rc) == {12: "VSC", 13: "VSC"}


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
    # Driver 1 comes out of the pits 23.5 s behind: more than the 20 s a live
    # prediction waits, so driver 2's lap-4 row can't know about that stop.
    assert tiny_race.loc[(2, 4), "behind_pitted"] == False  # noqa: E712
    assert tiny_race.loc[(2, 4), "gap_behind"] == build.KNOWN_AFTER_S


def test_field_pitted_counts_only_stops_already_made(tiny_race):
    # Driver 2 finished lap 4 before driver 1's in-lap ended, so the stop
    # isn't in driver 2's lap-4 count (by lap number it would be)...
    assert tiny_race.loc[(2, 4), "field_pitted"] == 0
    # ...but it is one lap later, and in the 3-lap count for a while.
    assert tiny_race.loc[(2, 5), "field_pitted"] == 1
    assert tiny_race.loc[(2, 6), "field_pitted_3"] == 1
    # A driver's own stop never counts.
    assert tiny_race.loc[(1, 5), "field_pitted"] == 0
