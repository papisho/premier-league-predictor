import pandas as pd
import pytest

from plpred.pipeline import (
    BOOK_COLS,
    backfill_market_picks,
    canonicalize_prediction_log,
    merge_predictions,
    should_retrain_end_of_gw,
)


def _log(rows):
    return pd.DataFrame(rows, columns=["match_id", "kickoff", "p_h"])


def test_kicked_off_predictions_are_frozen():
    now = pd.Timestamp("2026-12-06 12:00")
    existing = _log([
        ("played", pd.Timestamp("2026-12-05 15:00"), 0.40),
        ("upcoming", pd.Timestamp("2026-12-07 15:00"), 0.40),
    ])
    fresh = _log([
        ("played", pd.Timestamp("2026-12-05 15:00"), 0.99),
        ("upcoming", pd.Timestamp("2026-12-07 15:00"), 0.55),
        ("new", pd.Timestamp("2026-12-08 20:00"), 0.30),
    ])
    out = merge_predictions(existing, fresh, now).set_index("match_id")["p_h"]
    assert out["played"] == 0.40
    assert out["upcoming"] == 0.55
    assert out["new"] == 0.30
    assert len(out) == 3


def test_first_run_with_empty_log():
    now = pd.Timestamp("2026-12-01")
    fresh = _log([("m1", pd.Timestamp("2026-12-05 15:00"), 0.5)])
    out = merge_predictions(_log([]), fresh, now)
    assert list(out["match_id"]) == ["m1"]


def test_retrain_waits_for_open_gameweek_to_finish():
    fpl = pd.DataFrame([
        {"home": "A", "away": "B", "gameweek": 14, "finished": True, "finished_provisional": True},
        {"home": "C", "away": "D", "gameweek": 14, "finished": False, "finished_provisional": False},
    ])
    logged = pd.DataFrame([
        {"home": "A", "away": "B", "gameweek": 14, "result": "H"},
        {"home": "C", "away": "D", "gameweek": 14, "result": pd.NA},
    ])
    ok, reason = should_retrain_end_of_gw(logged, fpl, has_new_results=True)
    assert ok is False
    assert "waiting for gameweek 14" in reason


def test_retrain_runs_when_gameweek_complete_and_new_results():
    fpl = pd.DataFrame([
        {"home": "A", "away": "B", "gameweek": 14, "finished": False, "finished_provisional": True},
        {"home": "C", "away": "D", "gameweek": 14, "finished": False, "finished_provisional": True},
    ])
    logged = pd.DataFrame([
        {"home": "A", "away": "B", "gameweek": 14, "result": "H"},
        {"home": "C", "away": "D", "gameweek": 14, "result": "A"},
    ])
    ok, reason = should_retrain_end_of_gw(logged, fpl, has_new_results=True)
    assert ok is True
    assert "gameweek 14 complete" in reason


def test_retrain_bootstrap_without_live_model():
    ok, reason = should_retrain_end_of_gw(pd.DataFrame(), pd.DataFrame(), has_new_results=False, bootstrap=True)
    assert ok is True
    assert "bootstrap" in reason


def test_backfill_market_picks_from_probabilities():
    logged = pd.DataFrame([{
        "home": "Chelsea", "away": "Liverpool",
        "p_h": 0.28, "p_d": 0.26, "p_a": 0.46,
        "p_home_or_draw": 0.54, "p_away_or_draw": 0.72,
        "p_over25": 0.63, "p_btts": 0.66,
        "best_label": pd.NA, "goals_pick": pd.NA, "btts_pick": pd.NA,
        "best_p": pd.NA, "goals_p": pd.NA, "btts_p": pd.NA,
    }])
    out = backfill_market_picks(logged)
    assert out.loc[0, "best_label"] == "Liverpool or draw"
    assert out.loc[0, "goals_pick"] == "Over 2.5 goals"
    assert out.loc[0, "btts_pick"] == "BTTS yes"
    assert float(out.loc[0, "best_p"]) == pytest.approx(0.72)


def test_backfill_market_picks_preserves_frozen():
    logged = pd.DataFrame([{
        "home": "A", "away": "B",
        "p_h": 0.5, "p_d": 0.25, "p_a": 0.25,
        "p_home_or_draw": 0.75, "p_away_or_draw": 0.5,
        "p_over25": 0.4, "p_btts": 0.4,
        "best_label": "Under 2.5 goals", "best_p": 0.6,
        "goals_pick": "Under 2.5 goals", "goals_p": 0.6,
        "btts_pick": "BTTS no", "btts_p": 0.6,
    }])
    out = backfill_market_picks(logged)
    assert out.loc[0, "best_label"] == "Under 2.5 goals"
    assert out.loc[0, "btts_pick"] == "BTTS no"


def test_merge_predictions_keeps_book_odds_when_fresh_lacks_them():
    now = pd.Timestamp("2026-12-28 12:00")
    existing = pd.DataFrame([{
        "match_id": "upcoming",
        "kickoff": pd.Timestamp("2026-12-30 15:00"),
        "p_h": 0.4,
        "book_p_h": 0.45,
        "book_p_d": 0.28,
        "book_p_a": 0.27,
    }])
    fresh = pd.DataFrame([{
        "match_id": "upcoming",
        "kickoff": pd.Timestamp("2026-12-30 15:00"),
        "p_h": 0.55,
        "book_p_h": float("nan"),
        "book_p_d": float("nan"),
        "book_p_a": float("nan"),
    }])
    out = merge_predictions(existing, fresh, now).iloc[0]
    for col in BOOK_COLS:
        assert out[col] == existing.iloc[0][col]
    assert out["p_h"] == 0.55


def test_canonicalize_prediction_log_drops_afc_duplicates():
    logged = pd.DataFrame([
        {
            "match_id": "20261213_Sunderland_Nott'm Forest",
            "kickoff": pd.Timestamp("2026-12-13 14:00"),
            "home": "Sunderland", "away": "Nott'm Forest",
            "predicted_at": "2026-12-06", "result": pd.NA, "p_h": 0.4,
        },
        {
            "match_id": "20261213_Sunderland AFC_Nott'm Forest",
            "kickoff": pd.Timestamp("2026-12-13 14:00"),
            "home": "Sunderland AFC", "away": "Nott'm Forest",
            "predicted_at": "2026-12-07", "result": pd.NA, "p_h": 0.41,
        },
        {
            "match_id": "20261214_Hull City AFC_Tottenham",
            "kickoff": pd.Timestamp("2026-12-14 20:00"),
            "home": "Hull City AFC", "away": "Tottenham",
            "predicted_at": "2026-12-07", "result": pd.NA, "p_h": 0.3,
        },
    ])
    out = canonicalize_prediction_log(logged)
    assert len(out) == 2
    assert set(out["home"]) == {"Sunderland", "Hull"}
    assert "AFC" not in " ".join(out["match_id"])
