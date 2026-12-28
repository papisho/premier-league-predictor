import numpy as np
import pandas as pd

from plpred.features import build, feature_columns
from plpred.features import elo, form, odds, surprise


def test_elo_is_leak_free(games):
    """Changing a match result must not change the ratings going into that match."""
    base = elo.compute(games)
    altered = games.copy()
    i = 40
    altered.loc[i, ["fthg", "ftag"]] = [9.0, 0.0]
    after = elo.compute(altered)
    pd.testing.assert_frame_equal(base.loc[: i], after.loc[: i])
    assert not np.allclose(base.loc[i + 1:].values, after.loc[i + 1:].values)


def test_elo_ranks_strong_team_first(games):
    ratings = games.join(elo.compute(games))
    final = ratings.groupby("home")["elo_home"].last()
    assert final.idxmax() == "A" and final.idxmin() == "F"


def test_form_uses_only_previous_games(games):
    feats = form.compute(games)
    first = games.iloc[0]
    assert np.isnan(feats.loc[first["match_id"], "home_points_l5"])
    altered = games.copy()
    altered.loc[0, ["fthg", "ftag"]] = [0.0, 5.0]
    assert np.isnan(form.compute(altered).loc[first["match_id"], "home_points_l5"])


def test_fixture_rows_get_features(games):
    fixture = games.tail(1).copy()
    fixture[["fthg", "ftag", "ftr"]] = [np.nan, np.nan, None]
    fixture["kickoff"] += pd.Timedelta(days=7)
    fixture["match_id"] = "future"
    df = build(games, fixture)
    row = df[df["is_fixture"]].iloc[0]
    assert np.isnan(row["target"]) and not np.isnan(row["elo_diff"]) and not np.isnan(row["home_points_l5"])


def test_surprise_is_leak_free(games):
    g = odds.add_features(games)
    base = surprise.compute(g, None)
    altered = g.copy()
    i = 40
    altered.loc[i, ["fthg", "ftag", "ftr"]] = [9.0, 0.0, "H"]
    after = surprise.compute(altered, None)
    mid = g.iloc[i]["match_id"]
    pd.testing.assert_series_equal(base.loc[mid], after.loc[mid])


def test_sparse_columns_are_excluded(games):
    """Regression test: xG present in only a few training rows used to produce huge z-scores."""
    df = build(games, games.head(0))
    df.loc[df.index[-5:], ["home_xgf_l5"]] = 1.0
    df["home_gd_l5"] = df["away_gd_l5"] = 0.0
    cols = feature_columns(df)
    assert "home_xgf_l5" not in cols
    assert "elo_diff" in cols and "home_points_l5" in cols
