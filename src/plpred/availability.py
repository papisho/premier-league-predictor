"""Team availability from the latest Fantasy Premier League snapshot.

FPL only exposes current injury news, so there is no history to train on yet. Each run
saves a snapshot (see plpred.ingest.fpl); once a season of snapshots exists this can
become a model feature. For now it is shown on the site as context.
"""
from __future__ import annotations

import pandas as pd

UNAVAILABLE_STATUSES = {"i", "s", "u", "n"}  # injured, suspended, unavailable, not eligible


def key_absences(players: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Per team: how many of its top_n players (by FPL points this season) are doubtful or out."""
    if players.empty:
        return pd.DataFrame(columns=["team", "absent_key_players", "absent_share_points", "absent_names"])
    rows = []
    for team, g in players.groupby("team"):
        core = g.nlargest(top_n, "total_points")
        chance = core["chance_next_round"].fillna(100)
        out = core[core["status"].isin(UNAVAILABLE_STATUSES) | (chance < 50)]
        share = out["total_points"].sum() / max(core["total_points"].sum(), 1)
        rows.append({
            "team": team,
            "absent_key_players": len(out),
            "absent_share_points": round(float(share), 3),
            "absent_names": ", ".join(out["web_name"]),
        })
    return pd.DataFrame(rows)
