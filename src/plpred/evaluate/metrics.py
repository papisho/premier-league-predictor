"""Scoring rules for probabilistic H/D/A forecasts. Probability columns are ordered [H, D, A]."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _onehot(y: np.ndarray, k: int = 3) -> np.ndarray:
    out = np.zeros((len(y), k))
    out[np.arange(len(y)), y] = 1.0
    return out


def rps(probs: np.ndarray, y: np.ndarray) -> float:
    """Ranked Probability Score: mean squared error of cumulative probabilities.

    Respects outcome order, so predicting a draw when the home side wins is penalised
    less than predicting an away win. Lower is better.
    """
    cum_p = np.cumsum(probs, axis=1)[:, :-1]
    cum_o = np.cumsum(_onehot(y, probs.shape[1]), axis=1)[:, :-1]
    return float(np.mean(np.sum((cum_p - cum_o) ** 2, axis=1) / (probs.shape[1] - 1)))


def log_loss(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.sum((probs - _onehot(y, probs.shape[1])) ** 2, axis=1)))


def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(probs.argmax(axis=1) == y))


def score_all(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y, dtype=int)
    return {
        "n": int(len(y)),
        "rps": rps(probs, y),
        "log_loss": log_loss(probs, y),
        "brier": brier(probs, y),
        "accuracy": accuracy(probs, y),
    }


def compare(results: dict[str, tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """results: name -> (probs, y). Returns a table sorted by RPS."""
    rows = [{"model": name, **score_all(p, y)} for name, (p, y) in results.items()]
    return pd.DataFrame(rows).sort_values("rps").reset_index(drop=True)


def calibration_table(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Predicted vs observed frequency for each outcome, pooled into probability bins."""
    rows = []
    onehot = _onehot(np.asarray(y, dtype=int))
    edges = np.linspace(0, 1, bins + 1)
    for k, name in enumerate(["H", "D", "A"]):
        idx = np.clip(np.digitize(probs[:, k], edges) - 1, 0, bins - 1)
        for b in range(bins):
            mask = idx == b
            if mask.sum() >= 10:
                rows.append({"outcome": name, "predicted": probs[mask, k].mean(),
                             "observed": onehot[mask, k].mean(), "n": int(mask.sum())})
    return pd.DataFrame(rows)
