"""FPL provisional full-time results fill football-data lag."""
from __future__ import annotations

import pandas as pd

from plpred.ingest import merge_fpl_results
from plpred.ingest import fpl


def test_completed_results_uses_provisional_ft():
    fx = pd.DataFrame([
        {
            "gameweek": 14, "home": "Chelsea", "away": "Liverpool",
            "kickoff_utc": pd.Timestamp("2026-12-05 12:30:00", tz="UTC"),
            "finished": False, "finished_provisional": True, "minutes": 90,
            "fthg": 3, "ftag": 0,
        },
        {
            "gameweek": 14, "home": "Everton", "away": "Fulham",
            "kickoff_utc": pd.Timestamp("2026-12-06 14:00:00", tz="UTC"),
            "finished": False, "finished_provisional": False, "minutes": 45,
            "fthg": 1, "ftag": 0,
        },
    ])
    out = fpl.completed_results(fx, season=2026)
    assert len(out) == 1
    assert out.iloc[0]["home"] == "Chelsea"
    assert out.iloc[0]["ftr"] == "H"
    assert out.iloc[0]["fthg"] == 3


def test_merge_fpl_results_appends_missing_matches():
    matches = pd.DataFrame([
        {
            "match_id": "old", "season": 2026, "date": pd.Timestamp("2026-12-02"),
            "kickoff": pd.Timestamp("2026-12-02 15:00"), "home": "Arsenal", "away": "Man City",
            "fthg": 2, "ftag": 2, "ftr": "D",
        },
    ])
    fx = pd.DataFrame([
        {
            "gameweek": 14, "home": "Chelsea", "away": "Liverpool",
            "kickoff_utc": pd.Timestamp("2026-12-05 12:30:00", tz="UTC"),
            "finished": False, "finished_provisional": True, "minutes": 90,
            "fthg": 3, "ftag": 0,
        },
    ])
    out = merge_fpl_results(matches, fx)
    assert len(out) == 2
    row = out[(out.home == "Chelsea") & (out.away == "Liverpool")].iloc[0]
    assert row["ftr"] == "H"
    assert row["fthg"] == 3
