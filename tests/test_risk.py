"""Learned Risk picks and upset scoring."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plpred.bets import RiskBet, freeze_risk, select_risk
from plpred.risk import RiskModel, evaluate, picks, train_candidate


def test_select_risk_draw_in_band():
    row = {
        "home": "Everton",
        "away": "Man City",
        "p_h": 0.25,
        "p_d": 0.37,
        "p_a": 0.38,
        "book_p_h": 0.20,
        "book_p_d": 0.28,
        "book_p_a": 0.52,
    }
    bet = select_risk(row)
    assert bet is not None
    assert bet.side == "D"
    assert bet.label == "Draw"
    assert bet.probability == pytest.approx(0.37)


def test_select_risk_requires_model_at_least_book():
    row = {
        "home": "Everton",
        "away": "Man City",
        "p_h": 0.30,
        "p_d": 0.40,
        "p_a": 0.30,
        "book_p_h": 0.45,
        "book_p_d": 0.38,
        "book_p_a": 0.45,
    }
    assert select_risk(row) is None


def test_select_risk_skips_headline_pick():
    row = {
        "home": "Arsenal",
        "away": "Weakside",
        "p_h": 0.72,
        "p_d": 0.18,
        "p_a": 0.10,
        "book_p_h": 0.70,
        "book_p_d": 0.20,
        "book_p_a": 0.10,
    }
    assert select_risk(row) is None


def test_freeze_risk_marks_empty_decision():
    frozen = freeze_risk(None, "test-v1")
    assert frozen["risk_model"] == "test-v1"
    assert frozen["risk_side"] is None


def _fake_training(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        p = rng.dirichlet([2, 1, 2])
        book = rng.dirichlet([3, 1, 3])
        fav = 0 if book[0] >= book[2] else 2
        y = rng.choice(3, p=[0.45, 0.25, 0.30] if fav == 0 else [0.30, 0.25, 0.45])
        rows.append({
            "target": y,
            "p_h": p[0], "p_d": p[1], "p_a": p[2],
            "book_p_h": book[0], "book_p_d": book[1], "book_p_a": book[2],
            "home_book_resid_l5": rng.normal(),
            "away_book_resid_l5": rng.normal(),
            "home_book_upset_l5": rng.normal(),
            "away_book_upset_l5": rng.normal(),
            "home_model_resid_l5": rng.normal(),
            "away_model_resid_l5": rng.normal(),
            "home_model_upset_l5": rng.normal(),
            "away_model_upset_l5": rng.normal(),
        })
    return pd.DataFrame(rows)


def test_risk_model_scores_and_picks():
    train = _fake_training()
    model = RiskModel().fit(train)
    test = train.iloc[:5].copy()
    scored = model.scores(test)
    chosen = picks(model, test)
    assert len(scored) == 5
    assert len(chosen) == 5
    assert all(b is None or isinstance(b, RiskBet) for b in chosen)


def test_train_candidate_gate():
    rows = _fake_training(520)
    first = train_candidate(rows, None)
    assert first["promoted"] is True
    second = train_candidate(rows, first)
    assert "hit_rate" in second