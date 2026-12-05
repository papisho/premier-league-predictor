"""Convert decimal odds into probabilities with the bookmaker margin removed."""
from __future__ import annotations

import numpy as np
import pandas as pd


def implied_probs(odds: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Proportional (basic) normalisation: p_i = (1/o_i) / sum_j (1/o_j). Rows with missing odds stay NaN."""
    inv = 1.0 / np.asarray(odds, dtype=float)
    return inv / inv.sum(axis=1, keepdims=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    p = implied_probs(df[["odds_h", "odds_d", "odds_a"]])
    df["book_p_h"], df["book_p_d"], df["book_p_a"] = p[:, 0], p[:, 1], p[:, 2]
    ou = implied_probs(df[["odds_over25", "odds_under25"]])
    df["book_p_over25"] = ou[:, 0]

    # Closing line is known only at kickoff. Stored for benchmarking and for lagged
    # team features — not as a same-match input for mid-week predictions.
    if {"odds_close_h", "odds_close_d", "odds_close_a"}.issubset(df.columns):
        close = implied_probs(df[["odds_close_h", "odds_close_d", "odds_close_a"]])
        df["close_p_h"], df["close_p_d"], df["close_p_a"] = close[:, 0], close[:, 1], close[:, 2]
        df["odds_move_h"] = df["close_p_h"] - df["book_p_h"]
        df["odds_move_d"] = df["close_p_d"] - df["book_p_d"]
        df["odds_move_a"] = df["close_p_a"] - df["book_p_a"]
        df["odds_move_abs"] = df[["odds_move_h", "odds_move_d", "odds_move_a"]].abs().sum(axis=1)
    return df


def add_lagged_movement(df: pd.DataFrame) -> pd.DataFrame:
    """Per-team average absolute open→close movement over the previous 5 games.

    Shifted by one match so upcoming fixtures can use it mid-week.
    """
    if "odds_move_abs" not in df.columns:
        df["home_move_l5"] = np.nan
        df["away_move_l5"] = np.nan
        return df

    home = df[["match_id", "kickoff", "home"]].assign(move=df["odds_move_abs"], side="home")
    away = df[["match_id", "kickoff", "away"]].assign(move=df["odds_move_abs"], side="away")
    home = home.rename(columns={"home": "team"})
    away = away.rename(columns={"away": "team"})
    long = pd.concat([home, away], ignore_index=True).sort_values(["team", "kickoff"])
    long["move_l5"] = long.groupby("team")["move"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    h = long[long["side"] == "home"][["match_id", "move_l5"]].rename(columns={"move_l5": "home_move_l5"})
    a = long[long["side"] == "away"][["match_id", "move_l5"]].rename(columns={"move_l5": "away_move_l5"})
    return df.merge(h, on="match_id", how="left").merge(a, on="match_id", how="left")
