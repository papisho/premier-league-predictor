"""How far recent results strayed from what was expected before kickoff.

Two expectations are tracked per match: the bookmaker's (`book_p_*`) and this project's own
out-of-sample forecast. Every rolling value is shifted by one game, as in form.py, so a match
never sees its own result.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW = 5
UNDERDOG_BELOW = 0.40   # winning from under this probability counts as an upset
FAVOURITE_ABOVE = 0.60  # failing to win from over this probability counts as an upset

PROBS = ["p_h", "p_d", "p_a"]
BOOK = ["book_p_h", "book_p_d", "book_p_a"]


def _columns(source: str) -> list[str]:
    return [f"{side}_{source}_{stat}_l{WINDOW}" for side in ("home", "away") for stat in ("resid", "upset")]


BOOK_SURPRISE = _columns("book")
MODEL_SURPRISE = _columns("model")


def _team_long(games: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    """One row per team per match: points residual and upset flag, NaN until both are known."""
    gd = (games["fthg"] - games["ftag"]).to_numpy(float)
    frames = []
    for is_home, p_win, margin in ((1, probs[:, 0], gd), (0, probs[:, 2], -gd)):
        known = ~(np.isnan(margin) | np.isnan(probs).any(axis=1))
        points = np.select([margin > 0, margin == 0], [3.0, 1.0], default=0.0)
        won = margin > 0
        upset = (won & (p_win < UNDERDOG_BELOW)) | (~won & (p_win > FAVOURITE_ABOVE))
        frames.append(pd.DataFrame({
            "match_id": games["match_id"].to_numpy(), "kickoff": games["kickoff"].to_numpy(),
            "team": games["home" if is_home else "away"].to_numpy(), "is_home": is_home,
            "resid": np.where(known, points - (3 * p_win + probs[:, 1]), np.nan),
            "upset": np.where(known, upset.astype(float), np.nan),
        }))
    return pd.concat(frames, ignore_index=True).sort_values(["team", "kickoff"]).reset_index(drop=True)


def _rolling(games: pd.DataFrame, probs: np.ndarray, source: str) -> pd.DataFrame:
    long = _team_long(games, probs)
    grouped = long.groupby("team", sort=False)
    for stat in ("resid", "upset"):
        long[f"{source}_{stat}_l{WINDOW}"] = grouped[stat].transform(
            lambda s: s.shift(1).rolling(WINDOW, min_periods=1).mean()
        )
    keep = [f"{source}_{stat}_l{WINDOW}" for stat in ("resid", "upset")]
    sides = [
        long[long["is_home"] == flag].set_index("match_id")[keep].add_prefix(prefix)
        for flag, prefix in ((1, "home_"), (0, "away_"))
    ]
    return sides[0].join(sides[1])


def compute(games: pd.DataFrame, history: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-match surprise features indexed by match_id.

    `history` holds pre-kickoff probabilities keyed by season/home/away: `p_*` from this
    project's out-of-sample forecasts, and optionally `book_p_*` for results whose odds have
    not reached the results file yet.
    """
    key = ["season", "home", "away"]
    book = games[BOOK].to_numpy(float)
    model = np.full((len(games), 3), np.nan)
    if history is not None and not history.empty:
        hist = history.drop_duplicates(key, keep="last").reindex(columns=[*key, *PROBS, *BOOK])
        joined = games[key].merge(hist, on=key, how="left")
        model = joined[PROBS].to_numpy(float)
        book = np.where(np.isnan(book), joined[BOOK].to_numpy(float), book)
    return _rolling(games, book, "book").join(_rolling(games, model, "model"))
