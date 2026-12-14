"""Best / Risk / Smart bet selection from prediction-row markets."""
from __future__ import annotations

import pytest

from plpred.bets import (
    candidate_bets,
    freeze_market_picks,
    select_bets,
    select_btts_pick,
    select_goals_pick,
    select_smart,
    settle_best_label,
    settle_btts_label,
    settle_goals_label,
    settle_smart_side,
    smart_empty_reason,
)


CHELSEA_LIVERPOOL = {
    "home": "Chelsea",
    "away": "Liverpool",
    "p_h": 0.2833,
    "p_d": 0.2597,
    "p_a": 0.4570,
    "p_home_or_draw": 0.5430,
    "p_away_or_draw": 0.7167,
    "p_home_or_away": 0.7403,  # excluded from candidates
    "p_over25": 0.6350,
    "p_btts": 0.6615,
    "top_score": "1-1",
    "top_score_p": 0.1148,
    "book_p_h": 0.35,
    "book_p_d": 0.28,
    "book_p_a": 0.37,
    "exp_home_goals": 1.2,
    "exp_away_goals": 1.6,
}


def test_candidates_exclude_either_team_wins():
    labels = {b.label for b in candidate_bets(CHELSEA_LIVERPOOL)}
    assert "Either team wins" not in labels
    assert "Liverpool or draw" in labels
    assert "Under 2.5 goals" in labels
    assert "Correct score 1-1" in labels


def test_best_is_highest_probability():
    best, risk = select_bets(CHELSEA_LIVERPOOL)
    assert best is not None
    assert best.label == "Liverpool or draw"
    assert best.probability == pytest.approx(0.7167)
    assert risk is not None
    assert risk.family != best.family
    assert risk.probability >= 0.5
    # Next-best different family among >= 0.5 is BTTS 0.6615
    assert risk.label == "Both teams score"


def test_risk_none_when_no_other_family_clears_half():
    # Sparse row: only 1X2-style markets, so complementary O/U and BTTS cannot invent a Risk.
    row = {
        "home": "Arsenal",
        "away": "Weakside",
        "p_h": 0.82,
        "p_d": 0.12,
        "p_a": 0.06,
        "p_home_or_draw": 0.94,
        "p_away_or_draw": 0.18,
        "top_score": "2-0",
        "top_score_p": 0.15,
    }
    best, risk = select_bets(row)
    assert best is not None
    assert best.family == "home_dc"
    assert risk is None


def test_under15_used_when_present():
    row = {**CHELSEA_LIVERPOOL, "p_under15": 0.22, "p_under25": 0.365}
    labels = {b.label: b.probability for b in candidate_bets(row)}
    assert labels["Under 1.5 goals"] == 0.22
    assert labels["Under 2.5 goals"] == 0.365


def test_under25_derived_when_column_missing():
    labels = {b.label: b.probability for b in candidate_bets(CHELSEA_LIVERPOOL)}
    assert abs(labels["Under 2.5 goals"] - (1 - 0.6350)) < 1e-9


def test_smart_picks_largest_edge_vs_book():
    # Model likes Liverpool more than the book (0.457 vs 0.37 = +8.7pp).
    smart = select_smart(CHELSEA_LIVERPOOL)
    assert smart is not None
    assert smart.side == "A"
    assert smart.label == "Liverpool win"
    assert smart.edge == pytest.approx(0.087)
    assert "xG 1.2-1.6" in smart.blurb


def test_smart_none_when_edge_below_threshold():
    row = {
        **CHELSEA_LIVERPOOL,
        "p_h": 0.34,
        "p_d": 0.29,
        "p_a": 0.37,
        "book_p_h": 0.35,
        "book_p_d": 0.28,
        "book_p_a": 0.37,
    }
    assert select_smart(row) is None


def test_smart_none_without_book_odds():
    row = {k: v for k, v in CHELSEA_LIVERPOOL.items() if not k.startswith("book_")}
    assert select_smart(row) is None
    assert smart_empty_reason(row) == "No book odds yet"


def test_smart_empty_reason_when_edge_tiny():
    row = {
        **CHELSEA_LIVERPOOL,
        "p_h": 0.34, "p_d": 0.29, "p_a": 0.37,
        "book_p_h": 0.35, "book_p_d": 0.28, "book_p_a": 0.37,
    }
    assert "No clear edge" in smart_empty_reason(row)


def test_goals_pick_highest_among_lines():
    row = {
        **CHELSEA_LIVERPOOL,
        "p_over15": 0.78,
        "p_under15": 0.22,
        "p_over25": 0.55,
        "p_under25": 0.45,
        "p_over35": 0.30,
        "p_under35": 0.70,
    }
    goals = select_goals_pick(row)
    assert goals is not None
    assert goals.label == "Over 1.5 goals"
    assert goals.probability == pytest.approx(0.78)


def test_btts_pick_yes_when_over_half():
    pick = select_btts_pick(CHELSEA_LIVERPOOL)
    assert pick is not None
    assert pick.label == "BTTS yes"
    assert pick.probability == pytest.approx(0.6615)


def test_freeze_market_picks_keys():
    frozen = freeze_market_picks(CHELSEA_LIVERPOOL)
    assert frozen["best_label"] == "Liverpool or draw"
    assert frozen["goals_pick"] == "Over 2.5 goals"
    assert frozen["btts_pick"] == "BTTS yes"
    assert frozen["smart_side"] == "A"
    assert frozen["smart_label"] == "Liverpool win"
    assert frozen["smart_edge"] == pytest.approx(0.087)


def test_freeze_smart_skipped_without_books():
    row = {k: v for k, v in CHELSEA_LIVERPOOL.items() if not k.startswith("book_")}
    frozen = freeze_market_picks(row)
    assert frozen["smart_side"] is None
    assert frozen["smart_label"] is None
    assert frozen["best_label"] is not None


def test_settle_smart_side():
    assert settle_smart_side("A", "A") is True
    assert settle_smart_side("H", "D") is False
    assert settle_smart_side("X", "H") is None


def test_settle_goals_and_btts():
    assert settle_goals_label("Over 2.5 goals", 3) is True
    assert settle_goals_label("Over 2.5 goals", 2) is False
    assert settle_goals_label("Under 1.5 goals", 1) is True
    assert settle_btts_label("BTTS yes", 1, 1) is True
    assert settle_btts_label("BTTS no", 2, 0) is True


def test_settle_best_double_chance_and_home_win():
    assert settle_best_label(
        "Liverpool or draw", home="Chelsea", away="Liverpool", result="D", fthg=1, ftag=1,
    ) is True
    assert settle_best_label(
        "Chelsea win", home="Chelsea", away="Liverpool", result="A", fthg=0, ftag=2,
    ) is False
