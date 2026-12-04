"""Walk-forward evaluation of the secondary markets derived from the Dixon-Coles scoreline grid."""
from __future__ import annotations

import numpy as np
import pandas as pd

from plpred.evaluate.backtest import TRAIN_FROM, _weekly_buckets
from plpred.markets import summarise
from plpred.models.dixon_coles import DixonColes


def _brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def run(data: pd.DataFrame, seasons: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per-match predictions, summary table)."""
    data = data[data["target"].notna()].sort_values("kickoff")
    rows = []
    for season in seasons:
        test = data[data["season"] == season]
        buckets = _weekly_buckets(test)
        for b in sorted(buckets.unique()):
            week = test[buckets == b]
            seen = data[(data["season"] >= TRAIN_FROM) & (data["kickoff"] < week["kickoff"].min())]
            model = DixonColes().fit(seen)
            for (_, m), grid in zip(week.iterrows(), model.grids(week)):
                s = summarise(grid)
                rows.append({
                    "match_id": m["match_id"], "season": season,
                    "p_over25": s["p_over25"], "p_btts": s["p_btts"], "top_score": s["top_score"],
                    "book_p_over25": m["book_p_over25"],
                    "over25": int(m["fthg"] + m["ftag"] > 2.5),
                    "btts": int(m["fthg"] > 0 and m["ftag"] > 0),
                    "score": f"{int(m['fthg'])}-{int(m['ftag'])}",
                })
    preds = pd.DataFrame(rows)

    has_book = preds["book_p_over25"].notna()
    btts_rate = preds.groupby("season")["btts"].transform(
        lambda s: preds.loc[preds["season"] < s.name, "btts"].mean() if (preds["season"] < s.name).any() else s.mean()
    )
    summary = pd.DataFrame([
        {"market": "over 2.5 goals", "metric": "brier", "model": _brier(preds.loc[has_book, "p_over25"], preds.loc[has_book, "over25"]),
         "benchmark": _brier(preds.loc[has_book, "book_p_over25"], preds.loc[has_book, "over25"]), "benchmark_name": "bookmaker"},
        {"market": "over 2.5 goals", "metric": "accuracy", "model": float(((preds["p_over25"] > 0.5) == preds["over25"]).mean()),
         "benchmark": float(((preds.loc[has_book, "book_p_over25"] > 0.5) == preds.loc[has_book, "over25"]).mean()), "benchmark_name": "bookmaker"},
        {"market": "both teams score", "metric": "brier", "model": _brier(preds["p_btts"], preds["btts"]),
         "benchmark": _brier(btts_rate, preds["btts"]), "benchmark_name": "historical rate"},
        {"market": "correct score", "metric": "hit rate", "model": float((preds["top_score"] == preds["score"]).mean()),
         "benchmark": float((preds["score"] == "1-1").mean()), "benchmark_name": "always 1-1"},
    ])
    summary["n"] = len(preds)
    return preds, summary
