"""Walk-forward backtesting: every prediction is made by a model that never saw that match."""
from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import pandas as pd

from plpred.evaluate.metrics import compare, score_all
from plpred.models.base import Model

log = logging.getLogger(__name__)

TRAIN_FROM = 2003  # first three seasons are Elo burn-in


def _weekly_buckets(season_df: pd.DataFrame) -> pd.Series:
    start = season_df["kickoff"].min().normalize()
    return ((season_df["kickoff"] - start).dt.days // 7).astype(int)


def predict_season(factory: Callable[[], Model], data: pd.DataFrame, season: int,
                   train_from: int = TRAIN_FROM) -> pd.DataFrame:
    test = data[data["season"] == season]
    history = data[(data["season"] >= train_from) & (data["season"] < season)]
    model = factory()
    if model.refit == "season":
        probs = model.fit(history).predict_proba(test)
        out = test[["match_id", "season", "kickoff", "target"]].copy()
        out[["p_h", "p_d", "p_a"]] = probs
        out["model"] = model.name
        return out

    parts = []
    buckets = _weekly_buckets(test)
    for b in sorted(buckets.unique()):
        week = test[buckets == b]
        seen = data[(data["season"] >= train_from) & (data["kickoff"] < week["kickoff"].min())]
        probs = factory().fit(seen).predict_proba(week)
        part = week[["match_id", "season", "kickoff", "target"]].copy()
        part[["p_h", "p_d", "p_a"]] = probs
        part["model"] = model.name
        parts.append(part)
    return pd.concat(parts)


def walk_forward(factories: dict[str, Callable[[], Model]], data: pd.DataFrame,
                 test_seasons: list[int]) -> pd.DataFrame:
    data = data[data["target"].notna()].sort_values("kickoff")
    preds = []
    for name, factory in factories.items():
        for season in test_seasons:
            log.info("backtest %s season %s", name, season)
            p = predict_season(factory, data, season)
            p["model"] = name
            preds.append(p)
    return pd.concat(preds, ignore_index=True)


def summarise(preds: pd.DataFrame, by_season: bool = False) -> pd.DataFrame:
    if by_season:
        rows = []
        for (model, season), g in preds.groupby(["model", "season"]):
            rows.append({"model": model, "season": season,
                         **score_all(g[["p_h", "p_d", "p_a"]].to_numpy(), g["target"].to_numpy(int))})
        return pd.DataFrame(rows)
    return compare({
        m: (g[["p_h", "p_d", "p_a"]].to_numpy(), g["target"].to_numpy(int))
        for m, g in preds.groupby("model")
    })


def probs_matrix(preds: pd.DataFrame, model: str) -> tuple[np.ndarray, np.ndarray]:
    g = preds[preds["model"] == model].sort_values("match_id")
    return g[["p_h", "p_d", "p_a"]].to_numpy(), g["target"].to_numpy(int)
