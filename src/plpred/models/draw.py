"""Draw-aware hierarchical classifier.

Football draws are the hardest outcome and the least calibrated. This model first
predicts P(draw), then splits the remaining probability between home and away.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from plpred.features import feature_columns
from plpred.models.base import Model, normalise


class HierarchicalDraw(Model):
    name = "hierarchical_draw"

    def __init__(self, use_odds: bool = True, C: float = 0.01):
        self.use_odds = use_odds
        self.C = C

    def fit(self, train: pd.DataFrame) -> "HierarchicalDraw":
        self.cols_ = feature_columns(train, self.use_odds)
        y = train["target"].astype(int)
        X = train[self.cols_]

        self.draw_ = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=self.C, max_iter=2000),
        ).fit(X, (y == 1).astype(int))

        decisive = train[y != 1]
        self.side_ = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=self.C, max_iter=2000),
        ).fit(decisive[self.cols_], (decisive["target"].astype(int) == 0).astype(int))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.cols_]
        p_draw = self.draw_.predict_proba(X)[:, 1]
        p_home_given = self.side_.predict_proba(X)[:, 1]
        p_h = (1 - p_draw) * p_home_given
        p_a = (1 - p_draw) * (1 - p_home_given)
        return normalise(np.column_stack([p_h, p_draw, p_a]))


class DrawRecalibrated(Model):
    """Take a base 3-way model and re-fit only the draw mass with a binary head."""

    name = "draw_recalibrated"

    def __init__(self, base: Model | None = None, C: float = 0.01):
        from plpred.models.classifier import LogisticModel
        self.base = base or LogisticModel(C=C)
        self.C = C

    def fit(self, train: pd.DataFrame) -> "DrawRecalibrated":
        self.cols_ = feature_columns(train, True)
        self.base.fit(train)
        y = train["target"].astype(int)
        self.draw_ = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=self.C, max_iter=2000),
        ).fit(train[self.cols_], (y == 1).astype(int))
        # Blend weight chosen by minimising RPS on the last training season.
        last = train["season"].max()
        val = train[train["season"] == last]
        if len(val) < 50:
            self.alpha_ = 0.35
            return self
        base_p = self.base.predict_proba(val)
        draw_p = self.draw_.predict_proba(val[self.cols_])[:, 1]
        yv = val["target"].to_numpy(int)
        from plpred.evaluate.metrics import rps
        best_a, best = 0.35, 1e9
        for a in np.linspace(0.0, 0.7, 15):
            p = base_p.copy()
            p[:, 1] = a * draw_p + (1 - a) * base_p[:, 1]
            # Renormalise home/away to keep the non-draw mass consistent.
            non = 1 - p[:, 1]
            old_non = base_p[:, 0] + base_p[:, 2]
            scale = np.where(old_non > 1e-9, non / old_non, 0.0)
            p[:, 0] = base_p[:, 0] * scale
            p[:, 2] = base_p[:, 2] * scale
            p = normalise(p)
            score = rps(p, yv)
            if score < best:
                best, best_a = score, float(a)
        self.alpha_ = best_a
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        base_p = self.base.predict_proba(df)
        draw_p = self.draw_.predict_proba(df[self.cols_])[:, 1]
        p = base_p.copy()
        p[:, 1] = self.alpha_ * draw_p + (1 - self.alpha_) * base_p[:, 1]
        non = 1 - p[:, 1]
        old_non = base_p[:, 0] + base_p[:, 2]
        scale = np.where(old_non > 1e-9, non / old_non, 0.0)
        p[:, 0] = base_p[:, 0] * scale
        p[:, 2] = base_p[:, 2] * scale
        return normalise(p)
