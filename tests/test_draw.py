import numpy as np

from conftest import make_games
from plpred.features import add_derived, build
from plpred.models.draw import DrawRecalibrated, HierarchicalDraw


def _frame(n_seasons: int = 5):
    games = make_games(n_seasons=n_seasons, seed=2)
    df = add_derived(build(games, games.head(0)))
    return df[df["target"].notna()]


def test_hierarchical_draw_outputs_valid_probabilities():
    df = _frame()
    train, test = df[df["season"] < 2014], df[df["season"] == 2014]
    p = HierarchicalDraw().fit(train).predict_proba(test)
    assert p.shape == (len(test), 3)
    assert np.allclose(p.sum(axis=1), 1)
    assert (p >= 0).all()


def test_draw_recalibrated_learns_alpha():
    df = _frame(n_seasons=6)
    train, test = df[df["season"] < 2015], df[df["season"] == 2015]
    model = DrawRecalibrated().fit(train)
    assert 0 <= model.alpha_ <= 0.7
    p = model.predict_proba(test)
    assert np.allclose(p.sum(axis=1), 1)
