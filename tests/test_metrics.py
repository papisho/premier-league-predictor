import numpy as np
import pytest

from plpred.evaluate.metrics import accuracy, brier, log_loss, rps


def test_rps_perfect_and_worst():
    y = np.array([0, 2])
    assert rps(np.array([[1, 0, 0], [0, 0, 1]], float), y) == 0
    assert rps(np.array([[0, 0, 1], [1, 0, 0]], float), y) == pytest.approx(1.0)


def test_rps_rewards_near_misses():
    """Home win: putting mass on the draw beats putting it on the away win."""
    y = np.array([0])
    near = rps(np.array([[0.5, 0.5, 0.0]]), y)
    far = rps(np.array([[0.5, 0.0, 0.5]]), y)
    assert near < far
    assert near == pytest.approx(0.125)


def test_other_metrics():
    p = np.array([[0.6, 0.3, 0.1], [0.2, 0.3, 0.5]])
    y = np.array([0, 1])
    assert accuracy(p, y) == 0.5
    assert log_loss(p, y) == pytest.approx(-(np.log(0.6) + np.log(0.3)) / 2)
    assert brier(p, y) == pytest.approx(((0.4**2 + 0.3**2 + 0.1**2) + (0.2**2 + 0.7**2 + 0.5**2)) / 2)
