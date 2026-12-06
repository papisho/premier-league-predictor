"""Gameweek join, open-GW resolution, and predict scoping helpers."""
from __future__ import annotations

import pandas as pd

from plpred.gameweek import (
    attach_gameweek,
    build_gameweeks_payload,
    gameweek_complete,
    resolve_open_gameweek,
)
from plpred.features import form


def test_attach_gameweek_joins_on_date():
    fixtures = pd.DataFrame([
        {
            "match_id": "1", "home": "Arsenal", "away": "Chelsea",
            "kickoff": pd.Timestamp("2026-12-06 15:00"), "date": pd.Timestamp("2026-12-06"),
        },
    ])
    fpl = pd.DataFrame([
        {
            "home": "Arsenal", "away": "Chelsea", "gameweek": 15,
            "kickoff_utc": pd.Timestamp("2026-12-06 15:00", tz="UTC"),
            "finished": False,
        },
    ])
    out = attach_gameweek(fixtures, fpl)
    assert int(out.loc[0, "gameweek"]) == 15


def test_open_gw_advances_when_current_complete():
    events = pd.DataFrame([
        {"gameweek": 14, "is_current": True, "is_next": False, "finished": True, "name": "GW14"},
        {"gameweek": 15, "is_current": False, "is_next": True, "finished": False, "name": "GW15"},
    ])
    fpl = pd.DataFrame([
        {"home": "A", "away": "B", "gameweek": 14, "finished": False, "finished_provisional": True},
        {"home": "C", "away": "D", "gameweek": 14, "finished": False, "finished_provisional": True},
        {"home": "E", "away": "F", "gameweek": 15, "finished": False, "finished_provisional": False},
    ])
    logged = pd.DataFrame([
        {"home": "A", "away": "B", "gameweek": 14, "result": "H"},
        {"home": "C", "away": "D", "gameweek": 14, "result": "A"},
    ])
    assert gameweek_complete(14, fpl, logged)
    assert resolve_open_gameweek(events, fpl, logged) == 15


def test_open_gw_stays_when_ungraded():
    events = pd.DataFrame([
        {"gameweek": 14, "is_current": True, "is_next": False, "finished": False, "name": "GW14"},
        {"gameweek": 15, "is_current": False, "is_next": True, "finished": False, "name": "GW15"},
    ])
    fpl = pd.DataFrame([
        {"home": "A", "away": "B", "gameweek": 14, "finished": True},
        {"home": "C", "away": "D", "gameweek": 14, "finished": False},
    ])
    logged = pd.DataFrame([
        {"home": "A", "away": "B", "gameweek": 14, "result": "H"},
        {"home": "C", "away": "D", "gameweek": 14, "result": pd.NA},
    ])
    assert resolve_open_gameweek(events, fpl, logged) == 14


def test_gameweeks_payload_future_has_no_probs():
    events = pd.DataFrame([
        {"gameweek": 1, "is_current": False, "is_next": False, "finished": True, "name": "GW1"},
        {"gameweek": 2, "is_current": True, "is_next": False, "finished": False, "name": "GW2"},
        {"gameweek": 3, "is_current": False, "is_next": True, "finished": False, "name": "GW3"},
    ])
    fpl = pd.DataFrame([
        {
            "home": "Arsenal", "away": "Chelsea", "gameweek": 3, "finished": False,
            "kickoff_utc": pd.Timestamp("2027-01-10 15:00", tz="UTC"),
        },
    ])
    logged = pd.DataFrame([
        {
            "match_id": "m1", "kickoff": pd.Timestamp("2026-12-01"), "home": "A", "away": "B",
            "gameweek": 2, "p_h": 0.4, "p_d": 0.3, "p_a": 0.3, "pick": "H", "result": pd.NA,
        },
    ])
    payload = build_gameweeks_payload(
        season=2026, open_gw=2, predicted_gw=2, events=events, fpl_fx=fpl,
        logged=logged, generated_at="now",
    )
    by_gw = {b["gameweek"]: b for b in payload["gameweeks"]}
    assert by_gw[2]["status"] == "current"
    assert by_gw[3]["status"] == "future"
    assert "p_h" not in by_gw[3]["matches"][0]
    assert by_gw[3]["matches"][0]["home"] == "Arsenal"


def test_red_rolling_is_shifted():
    games = pd.DataFrame([
        {
            "match_id": "m1", "season": 2020, "kickoff": pd.Timestamp("2020-08-01"),
            "home": "A", "away": "B", "fthg": 1, "ftag": 0,
            "hs": 5, "as_": 4, "hst": 2, "ast": 1, "hxg": 1.0, "axg": 0.5,
            "hy": 1, "ay": 0, "hr": 1, "ar": 0,
        },
        {
            "match_id": "m2", "season": 2020, "kickoff": pd.Timestamp("2020-08-08"),
            "home": "A", "away": "C", "fthg": 0, "ftag": 0,
            "hs": 5, "as_": 4, "hst": 2, "ast": 1, "hxg": 1.0, "axg": 0.5,
            "hy": 0, "ay": 0, "hr": 0, "ar": 0,
        },
    ])
    feats = form.compute(games)
    # First match for A has no prior reds.
    assert pd.isna(feats.loc["m1", "home_reds_l5"])
    # Second match sees the previous red.
    assert feats.loc["m2", "home_reds_l5"] == 1.0
