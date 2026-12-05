import numpy as np
import pandas as pd

from plpred.features.odds import add_features, add_lagged_movement


def test_lagged_movement_uses_only_previous_matches():
    df = pd.DataFrame({
        "match_id": ["a", "b", "c"],
        "kickoff": pd.to_datetime(["2020-01-01", "2020-01-08", "2020-01-15"]),
        "home": ["X", "X", "Y"],
        "away": ["Y", "Z", "X"],
        "odds_h": [2.0, 2.0, 2.0], "odds_d": [3.2, 3.2, 3.2], "odds_a": [4.0, 4.0, 4.0],
        "odds_over25": [1.8, 1.8, 1.8], "odds_under25": [2.0, 2.0, 2.0],
        "odds_close_h": [1.8, 2.2, 2.0], "odds_close_d": [3.4, 3.2, 3.2], "odds_close_a": [4.5, 3.5, 4.0],
    })
    out = add_lagged_movement(add_features(df))
    assert np.isnan(out.loc[0, "home_move_l5"])
    assert not np.isnan(out.loc[1, "home_move_l5"])
