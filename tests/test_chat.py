"""Ask AI grounding and external-mode detection (no live provider calls)."""
from __future__ import annotations

import pandas as pd

from plpred.chat import build_model_context, wants_external


def test_wants_external_phrase():
    assert wants_external("use external: who is injured?") is True
    assert wants_external("Use External please") is True
    assert wants_external("what is our Smart hit rate?") is False
    assert wants_external("normal question", toggle=True) is True


def test_build_model_context_from_log_only():
    log = pd.DataFrame([
        {
            "kickoff": pd.Timestamp("2026-12-05"),
            "gameweek": 14,
            "home": "Chelsea",
            "away": "Liverpool",
            "pick": "A",
            "result": "H",
            "correct": 0,
            "rps": 0.3,
            "best_label": "Liverpool or draw",
            "best_correct": 0,
            "goals_pick": "Over 2.5 goals",
            "goals_correct": 1,
            "btts_pick": "BTTS yes",
            "btts_correct": 0,
            "smart_label": "Liverpool win",
            "smart_side": "A",
            "smart_correct": 0,
        },
        {
            "kickoff": pd.Timestamp("2026-12-13"),
            "gameweek": 15,
            "home": "Arsenal",
            "away": "Bournemouth",
            "pick": "H",
            "result": pd.NA,
            "correct": pd.NA,
            "p_h": 0.5,
            "best_label": "Arsenal or draw",
            "goals_pick": "Over 1.5 goals",
            "btts_pick": "BTTS yes",
            "smart_label": pd.NA,
            "smart_side": pd.NA,
        },
    ])
    ctx = build_model_context(log)
    assert "MODEL_CONTEXT" in ctx
    assert "1X2 pick accuracy" in ctx
    assert "Smart market" in ctx
    assert "Chelsea vs Liverpool" in ctx
    assert "Arsenal vs Bournemouth" in ctx
    assert "Upcoming" in ctx
