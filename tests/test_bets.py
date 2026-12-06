"""Best / Risk / Smart bet selection from prediction-row markets."""
from __future__ import annotations

import pytest

from plpred.bets import candidate_bets, select_bets, select_smart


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
