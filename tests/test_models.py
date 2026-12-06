import numpy as np
import pytest

from conftest import make_games
from plpred.features import add_derived, build
from plpred.markets import align_grid, summarise
from plpred.models import DixonColes, LogisticModel
from plpred.models.dixon_coles import grid_to_hda, score_grid


def test_dixon_coles_recovers_team_order():
    games = make_games(n_seasons=12, seed=1)
    m = DixonColes(xi=0.0, window_days=100_000, ridge=0.1).fit(games)
    ratings = m.ratings().set_index("team")
    assert ratings["strength"].idxmax() == "A"
    assert ratings["strength"].idxmin() == "F"
    assert 0.1 < m.home_ < 0.4
    p = m.predict_proba(games.head(5))
    assert np.allclose(p.sum(axis=1), 1)


def test_unknown_team_gets_promoted_prior():
    games = make_games(n_seasons=2)
    m = DixonColes().fit(games)
    row = games.head(1).assign(home="Newcomer")
    lam, _ = m.expected_goals(row)[0]
    assert lam < m.expected_goals(games.head(1).assign(home="A"))[0][0]


def test_score_grid_is_distribution():
    g = score_grid(1.5, 1.1, -0.1)
    assert g.sum() == pytest.approx(1)
    assert grid_to_hda(g).sum() == pytest.approx(1)


def test_markets_are_consistent_with_aligned_probabilities():
    target = np.array([0.5, 0.3, 0.2])
    g = align_grid(score_grid(1.4, 1.2, -0.05), target)
    assert grid_to_hda(g) == pytest.approx(target)
    s = summarise(g)
    assert s["p_home_or_draw"] == pytest.approx(0.8)
    assert s["p_home_or_away"] == pytest.approx(0.7)
    assert 0 < s["p_over25"] < 1 and 0 < s["p_btts"] < 1
    assert s["p_under25"] == pytest.approx(1 - s["p_over25"])
    assert s["p_over15"] == pytest.approx(1 - s["p_under15"])
    assert s["p_over35"] == pytest.approx(1 - s["p_under35"])
    assert 0 < s["p_under15"] <= s["p_under25"] <= s["p_under35"]
    assert s["top_score"].count("-") == 1


def test_logistic_handles_missing_features():
    df = add_derived(build(make_games(n_seasons=4), make_games().head(0)))
    df = df[df["target"].notna()]
    train, test = df[df["season"] < 2013], df[df["season"] == 2013].copy()
    test.loc[test.index[:3], "elo_diff"] = np.nan
    p = LogisticModel().fit(train).predict_proba(test)
    assert np.allclose(p.sum(axis=1), 1) and not np.isnan(p).any()
