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
    return df
