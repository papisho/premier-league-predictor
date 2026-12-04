"""Feature-based W/D/L classifiers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from scipy.optimize import minimize_scalar
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from plpred.evaluate.metrics import log_loss
from plpred.features import feature_columns
from plpred.models.base import Model, normalise


def _split_last_season(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    last = train["season"].max()
    return train[train["season"] < last], train[train["season"] == last]


def _temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Single-parameter calibration: softmax(logits / T), with T fitted on a held-out season."""
    def nll(t: float) -> float:
        return log_loss(_softmax(logits / t), y)
    return float(minimize_scalar(nll, bounds=(0.5, 3.0), method="bounded").x)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class LogisticModel(Model):
    name = "logistic"

    def __init__(self, use_odds: bool = True, C: float = 0.01):
        self.use_odds = use_odds
        self.C = C
        if not use_odds:
            self.name = "logistic_no_odds"

    def fit(self, train: pd.DataFrame) -> "LogisticModel":
        self.cols_ = feature_columns(train, self.use_odds)
        self.pipe_ = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=self.C, max_iter=2000),
        ).fit(train[self.cols_], train["target"].astype(int))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipe_.predict_proba(df[self.cols_])


class LGBMModel(Model):
    """Gradient boosting. Early stopping and temperature calibration use the last training
    season as a validation set, then the model is refit on everything."""

    name = "lightgbm"

    # Tuned on 2016-18 walk-forward, kept separate from the 2019+ test seasons.
    PARAMS = dict(
        objective="multiclass", learning_rate=0.01, num_leaves=4, min_child_samples=300,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.4, reg_lambda=20.0, verbose=-1,
    )

    def __init__(self, use_odds: bool = True, seed: int = 0):
        self.use_odds = use_odds
        self.seed = seed
        if not use_odds:
            self.name = "lightgbm_no_odds"

    def fit(self, train: pd.DataFrame) -> "LGBMModel":
        self.cols_ = feature_columns(train, self.use_odds)
        fit_part, val = _split_last_season(train)
        probe = LGBMClassifier(n_estimators=2000, random_state=self.seed, **self.PARAMS)
        probe.fit(
            fit_part[self.cols_], fit_part["target"].astype(int),
            eval_X=(val[self.cols_],), eval_y=(val["target"].astype(int),),
            callbacks=[early_stopping(100, verbose=False)],
        )
        self.n_estimators_ = max(50, probe.best_iteration_ or 200)
        raw = probe.predict_proba(val[self.cols_], raw_score=True)
        self.temperature_ = _temperature(raw, val["target"].to_numpy(dtype=int))
        self.clf_ = LGBMClassifier(
            n_estimators=int(self.n_estimators_ * len(train) / len(fit_part)),
            random_state=self.seed, **self.PARAMS,
        ).fit(train[self.cols_], train["target"].astype(int))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raw = self.clf_.predict_proba(df[self.cols_], raw_score=True)
        return normalise(_softmax(raw / self.temperature_))

    def feature_importance(self) -> pd.Series:
        imp = self.clf_.booster_.feature_importance(importance_type="gain")
        return pd.Series(imp, index=self.cols_).sort_values(ascending=False)
