"""Where the forecasts miss, and whether a feature group earns its place in the match model."""
from __future__ import annotations

import numpy as np
import pandas as pd

from plpred.evaluate import backtest
from plpred.evaluate.metrics import rps
from plpred.models.classifier import LGBMModel, LogisticModel
from plpred.models.dixon_coles import DixonColes
from plpred.models.ensemble import walk_forward as ensemble_walk_forward

KEY = ["season", "home", "away"]
PROBS = ["p_h", "p_d", "p_a"]
BOOK = ["book_p_h", "book_p_d", "book_p_a"]
SHORT_REST_DAYS = 4
WEAK_FAVOURITE = 0.45


def _row_rps(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.array([rps(p[i:i + 1], y[i:i + 1]) for i in range(len(y))])


def miss_patterns(preds: pd.DataFrame, games: pd.DataFrame, source: str) -> pd.DataFrame:
    """preds: season, home, away, p_h, p_d, p_a. A miss is a headline pick that did not happen."""
    context = [*KEY, "target", "home_promoted", "away_promoted", "home_rest_days", "away_rest_days", *BOOK]
    df = preds[[*KEY, *PROBS]].merge(games[context], on=KEY)
    df = df[df["target"].notna()]
    if df.empty:
        return pd.DataFrame()
    y, p = df["target"].to_numpy(int), df[PROBS].to_numpy(float)
    miss = p.argmax(axis=1) != y
    model_rps = _row_rps(p, y)
    book = df[BOOK].to_numpy(float)
    has_book = ~np.isnan(book).any(axis=1)
    book_rps = np.full(len(df), np.nan)
    book_rps[has_book] = _row_rps(book[has_book], y[has_book])

    patterns = {
        "all matches": np.ones(len(df), bool),
        "ended in a draw": y == 1,
        "promoted team involved": (df[["home_promoted", "away_promoted"]].max(axis=1) > 0).to_numpy(),
        f"short rest (<= {SHORT_REST_DAYS} days)":
            (df[["home_rest_days", "away_rest_days"]].min(axis=1) <= SHORT_REST_DAYS).to_numpy(),
        f"favourite under {WEAK_FAVOURITE:.0%}": p.max(axis=1) < WEAK_FAVOURITE,
    }
    rows = []
    for name, mask in patterns.items():
        if not mask.any():
            continue
        both = mask & has_book
        rows.append({
            "source": source, "pattern": name, "n": int(mask.sum()), "share_of_matches": mask.mean(),
            "miss_rate": miss[mask].mean(), "share_of_misses": (miss & mask).sum() / max(miss.sum(), 1),
            "model_rps": model_rps[mask].mean(),
            # Same matches on both sides, so rows without odds do not distort the gap.
            "gap_to_bookmaker": (model_rps[both] - book_rps[both]).mean() if both.any() else np.nan,
        })
    return pd.DataFrame(rows)


def surprise_gate(games: pd.DataFrame, first_season: int, report_from: int, last_season: int,
                  n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Walk-forward RPS of the production mix with and without the surprise features."""
    components = ["logistic", "lightgbm", "dixon_coles"]
    seasons = list(range(first_season, last_season + 1))
    shared = backtest.walk_forward({"dixon_coles": DixonColes}, games, seasons)
    scored = {}
    for label, flag in (("current", False), ("with_surprise", True)):
        own = backtest.walk_forward({
            "logistic": lambda: LogisticModel(use_surprise=flag),
            "lightgbm": lambda: LGBMModel(use_surprise=flag),
        }, games, seasons)
        preds = pd.concat([own, shared], ignore_index=True)
        ens = ensemble_walk_forward(preds, components, list(range(report_from, last_season + 1)))
        for name in ("logistic", "lightgbm", "ensemble"):
            part = (ens if name == "ensemble" else preds[preds["model"] == name]).sort_values("match_id")
            part = part[part["season"] >= report_from]
            scored[(name, label)] = _row_rps(part[PROBS].to_numpy(float), part["target"].to_numpy(int))

    rng = np.random.default_rng(seed)
    rows = []
    for name in ("logistic", "lightgbm", "ensemble"):
        diff = scored[(name, "with_surprise")] - scored[(name, "current")]
        boot = rng.choice(diff, size=(n_boot, len(diff))).mean(axis=1)
        rows.append({
            "model": name, "n": len(diff), "current_rps": scored[(name, "current")].mean(),
            "with_surprise_rps": scored[(name, "with_surprise")].mean(), "delta_rps": diff.mean(),
            "delta_low": np.quantile(boot, 0.025), "delta_high": np.quantile(boot, 0.975),
        })
    return pd.DataFrame(rows)
