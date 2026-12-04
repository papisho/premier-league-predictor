import pandas as pd

from plpred.pipeline import merge_predictions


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
