"""Derive every market from one scoreline probability grid.

grid[i, j] = P(home scores i, away scores j). The Dixon-Coles grid is first rescaled so
its home-win / draw / away-win regions sum to the ensemble's probabilities; that keeps
correct-score, over/under and BTTS numbers consistent with the headline W/D/L pick.
"""
from __future__ import annotations

import numpy as np


def align_grid(grid: np.ndarray, hda: np.ndarray) -> np.ndarray:
    lower = np.tril(np.ones_like(grid, dtype=bool), -1)  # home wins: i > j
    diag = np.eye(len(grid), dtype=bool)
    upper = np.triu(np.ones_like(grid, dtype=bool), 1)
    out = grid.copy()
    for mask, target in zip((lower, diag, upper), hda):
        total = grid[mask].sum()
        if total > 0:
            out[mask] *= target / total
    return out / out.sum()


def top_scores(grid: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
    flat = np.argsort(grid, axis=None)[::-1][:k]
    return [(f"{i}-{j}", float(grid[i, j])) for i, j in zip(*np.unravel_index(flat, grid.shape))]


def summarise(grid: np.ndarray) -> dict[str, float | str]:
    n = len(grid)
    i, j = np.indices((n, n))
    p_h, p_d, p_a = grid[i > j].sum(), grid[i == j].sum(), grid[i < j].sum()
    best = top_scores(grid, 3)
    return {
        "p_home_or_draw": float(p_h + p_d),
        "p_away_or_draw": float(p_a + p_d),
        "p_home_or_away": float(p_h + p_a),
        "p_over15": float(grid[(i + j) > 1].sum()),
        "p_under15": float(grid[(i + j) <= 1].sum()),
        "p_over25": float(grid[(i + j) > 2].sum()),
        "p_under25": float(grid[(i + j) <= 2].sum()),
        "p_over35": float(grid[(i + j) > 3].sum()),
        "p_under35": float(grid[(i + j) <= 3].sum()),
        "p_btts": float(grid[(i > 0) & (j > 0)].sum()),
        "p_home_clean_sheet": float(grid[:, 0].sum()),
        "p_away_clean_sheet": float(grid[0, :].sum()),
        "exp_home_goals": float((grid.sum(axis=1) * np.arange(n)).sum()),
        "exp_away_goals": float((grid.sum(axis=0) * np.arange(n)).sum()),
        "top_score": best[0][0],
        "top_score_p": best[0][1],
        "top_scores": ", ".join(f"{s} ({p:.0%})" for s, p in best),
    }
