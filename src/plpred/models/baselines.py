"""The three benchmarks every real model has to beat."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from plpred.models.base import Model, normalise


class BaseRate(Model):
    """Always predicts the historical H/D/A frequencies (home win is always the pick)."""

    name = "base_rate"

    def fit(self, train: pd.DataFrame) -> "BaseRate":
        self.p_ = np.bincount(train["target"].astype(int), minlength=3) / len(train)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.tile(self.p_, (len(df), 1))


class EloLogit(Model):
    """Multinomial logistic regression on the pre-match Elo gap only."""

    name = "elo_only"

    def fit(self, train: pd.DataFrame) -> "EloLogit":
        self.clf_ = LogisticRegression(max_iter=1000).fit(train[["elo_diff"]] / 100, train["target"].astype(int))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf_.predict_proba(df[["elo_diff"]] / 100)


class Bookmaker(Model):
    """Market-average pre-match odds with the margin removed. Falls back to Elo when odds are missing."""

    name = "bookmaker"

    def fit(self, train: pd.DataFrame) -> "Bookmaker":
        self.fallback_ = EloLogit().fit(train)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        p = df[["book_p_h", "book_p_d", "book_p_a"]].to_numpy(dtype=float, copy=True)
        missing = np.isnan(p).any(axis=1)
        if missing.any():
            p[missing] = self.fallback_.predict_proba(df[missing])
        return normalise(p)
