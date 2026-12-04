from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Model(ABC):
    """Every model maps a feature frame to an (n, 3) array of [H, D, A] probabilities.

    refit="season": trained once on all seasons before the test season. Its features
        (Elo, form) still update match by match, so it tracks in-season changes.
    refit="weekly": rating models with no in-season features; refit on all results
        before each test week.
    """

    name: str = "model"
    refit: str = "season"

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> "Model": ...

    @abstractmethod
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray: ...


def normalise(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, None)
    return p / p.sum(axis=1, keepdims=True)
