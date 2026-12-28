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

MATCH_ODDS = ["book_p_h", "book_p_d", "book_p_a"]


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
    """L2-regularised multinomial logistic regression.

    Odds dominate the fit, so filling missing odds with the training median turns every
    fixture into an average home favourite (walk-forward RPS 0.222 instead of 0.200). Rows
    without odds therefore go to a second fit that never saw odds (0.203)."""

    name = "logistic"

    def __init__(self, use_odds: bool = True, C: float = 0.01, use_surprise: bool | None = None):
        self.use_odds = use_odds
        self.C = C
        self.use_surprise = use_surprise
        if not use_odds:
            self.name = "logistic_no_odds"

    def _pipeline(self):
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=self.C, max_iter=2000),
        )

    def fit(self, train: pd.DataFrame) -> "LogisticModel":
        # Models pickled before use_surprise existed do not have the attribute.
        self.cols_ = feature_columns(train, self.use_odds, getattr(self, "use_surprise", None))
        self.pipe_ = self._pipeline().fit(train[self.cols_], train["target"].astype(int))
        return self.fit_fallback(train) if self.use_odds else self

    def fit_fallback(self, train: pd.DataFrame) -> "LogisticModel":
        self.fallback_cols_ = feature_columns(train, False, getattr(self, "use_surprise", None))
        self.fallback_ = self._pipeline().fit(train[self.fallback_cols_], train["target"].astype(int))
        return self

    @property
    def needs_fallback(self) -> bool:
        return self.use_odds and not hasattr(self, "fallback_")

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        probs = self.pipe_.predict_proba(df[self.cols_])
        if self.use_odds and not self.needs_fallback:
            no_odds = df[MATCH_ODDS].isna().any(axis=1).to_numpy()
            if no_odds.any():
                probs[no_odds] = self.fallback_.predict_proba(df.loc[no_odds, self.fallback_cols_])
        return probs


class LGBMModel(Model):
    """Gradient boosting. Early stopping and temperature calibration use the last training
    season as a validation set, then the model is refit on everything."""

    name = "lightgbm"

    # Tuned on 2016-18 walk-forward, kept separate from the 2019+ test seasons.
    PARAMS = dict(
        objective="multiclass", learning_rate=0.01, num_leaves=4, min_child_samples=300,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.4, reg_lambda=20.0, verbose=-1,
    )

    def __init__(self, use_odds: bool = True, seed: int = 0, use_surprise: bool | None = None):
        self.use_odds = use_odds
        self.seed = seed
        self.use_surprise = use_surprise
        if not use_odds:
            self.name = "lightgbm_no_odds"

    def fit(self, train: pd.DataFrame) -> "LGBMModel":
        self.cols_ = feature_columns(train, self.use_odds, getattr(self, "use_surprise", None))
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
