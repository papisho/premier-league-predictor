"""Out-of-sample forecasts this project has made: walk-forward backtest plus the frozen live log.

The database is rebuilt from scratch on every scheduled run, so the backtest forecasts are kept
in a committed CSV. Nothing here may contain an in-sample fit: these probabilities are used as
"what we expected before kickoff".
"""
from __future__ import annotations

import pandas as pd

from plpred.config import PREDICTION_LOG, ROOT

OOS_FILE = ROOT / "reports" / "oos_predictions.csv"
KEY = ["season", "home", "away"]
PROBS = ["p_h", "p_d", "p_a"]
BOOK = ["book_p_h", "book_p_d", "book_p_a"]


def save_oos(preds: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Keep the ensemble's walk-forward forecasts. The ensemble needs earlier seasons to learn its
    weights, so the first backtest seasons fall back to the walk-forward logistic model."""
    ens = preds[preds["model"] == "ensemble"]
    early = preds[(preds["model"] == "logistic") & ~preds["match_id"].isin(ens["match_id"])]
    out = pd.concat([early, ens])[["match_id", "model", *PROBS]]
    out = out.merge(games[["match_id", "kickoff", *KEY]], on="match_id", how="inner").sort_values(["kickoff", "home"])
    out = out[["match_id", *KEY, "model", *PROBS]]
    OOS_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OOS_FILE, index=False, float_format="%.4f")
    return out


def load() -> pd.DataFrame:
    """One row per match. A frozen live prediction wins over the backtest for the same match."""
    frames = []
    if OOS_FILE.exists():
        frames.append(pd.read_csv(OOS_FILE).assign(source="backtest"))
    if PREDICTION_LOG.exists():
        live = pd.read_csv(PREDICTION_LOG)
        frames.append(live.assign(source="live"))
    cols = [*KEY, *PROBS, *BOOK, "source"]
    if not frames:
        return pd.DataFrame(columns=cols)
    out = pd.concat([f.reindex(columns=cols) for f in frames], ignore_index=True)
    return out.drop_duplicates(KEY, keep="last").reset_index(drop=True)
