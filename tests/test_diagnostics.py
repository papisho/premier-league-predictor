import numpy as np
import pandas as pd

from plpred.evaluate.diagnostics import miss_patterns


def test_miss_patterns_counts_draws(games):
    feats = games.copy()
    feats["target"] = feats["ftr"].map({"H": 0, "D": 1, "A": 2})
    feats["book_p_h"], feats["book_p_d"], feats["book_p_a"] = 0.4, 0.3, 0.3
    feats["home_promoted"] = feats["away_promoted"] = 0
    feats["home_rest_days"] = feats["away_rest_days"] = 7
    preds = feats[["season", "home", "away"]].assign(p_h=0.5, p_d=0.25, p_a=0.25)
    report = miss_patterns(preds, feats, "test")
    assert not report.empty
    draw_row = report[report["pattern"] == "ended in a draw"].iloc[0]
    assert draw_row["n"] > 0