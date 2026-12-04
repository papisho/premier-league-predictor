"""Weighted average of component models, with weights learned from out-of-sample predictions."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from plpred.evaluate.metrics import rps
from plpred.models.base import Model, normalise


def simplex_grid(k: int, step: float = 0.05):
    ticks = np.round(np.arange(0, 1 + 1e-9, step), 4)
    for combo in itertools.product(ticks, repeat=k - 1):
        if sum(combo) <= 1 + 1e-9:
            yield np.array([*combo, 1 - sum(combo)])


def fit_weights(preds: pd.DataFrame, components: list[str], step: float = 0.05) -> dict[str, float]:
    """preds: long backtest frame (match_id, model, p_h, p_d, p_a, target). Minimises RPS."""
    wide = {m: preds[preds["model"] == m].set_index("match_id").sort_index() for m in components}
    ids = sorted(set.intersection(*(set(w.index) for w in wide.values())))
    stack = np.stack([wide[m].loc[ids, ["p_h", "p_d", "p_a"]].to_numpy() for m in components])
    y = wide[components[0]].loc[ids, "target"].to_numpy(int)
    best = min(simplex_grid(len(components), step), key=lambda w: rps(np.tensordot(w, stack, 1), y))
    return {m: round(float(w), 4) for m, w in zip(components, best)}


def walk_forward(preds: pd.DataFrame, components: list[str], test_seasons: list[int]) -> pd.DataFrame:
    """For each test season, weights come only from earlier seasons' backtest predictions."""
    out = []
    for season in test_seasons:
        history = preds[preds["season"] < season]
        if history.empty:
            continue
        w = fit_weights(history, components)
        cur = preds[(preds["season"] == season) & preds["model"].isin(components)]
        wide = cur.pivot_table(index="match_id", columns="model", values=["p_h", "p_d", "p_a"])
        meta = cur.drop_duplicates("match_id").set_index("match_id")[["season", "kickoff", "target"]]
        p = sum(w[m] * wide.xs(m, axis=1, level="model")[["p_h", "p_d", "p_a"]] for m in components)
        frame = meta.join(p).reset_index()
        frame["model"] = "ensemble"
        frame["weights"] = str({k: round(v, 2) for k, v in w.items()})
        out.append(frame)
    return pd.concat(out, ignore_index=True)


class Ensemble(Model):
    """Production ensemble: fixed weights over already-configured component models."""

    name = "ensemble"

    def __init__(self, components: dict[str, Model], weights: dict[str, float]):
        self.components = components
        self.weights = weights

    def fit(self, train: pd.DataFrame) -> "Ensemble":
        for m in self.components.values():
            m.fit(train)
        return self

    def component_probs(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        return {name: m.predict_proba(df) for name, m in self.components.items()}

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        parts = self.component_probs(df)
        return normalise(sum(self.weights[n] * p for n, p in parts.items()))
