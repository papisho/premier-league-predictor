"""Rolling team form. Every rolling value is shifted by one game so it only uses matches
that finished before the one being predicted."""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = (5, 10)
ROLL_STATS = [
    "points", "gf", "ga", "shots_f", "shots_a", "sot_f", "sot_a", "xgf", "xga",
    "yellows", "reds",
]
VENUE_STATS = ["points", "gf", "ga"]


def team_long(games: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match, from that team's perspective."""
    base = games[["match_id", "season", "kickoff"]]
    # Card columns are optional on sparse fixture rows; treat missing as NaN.
    def _card(col: str) -> pd.Series:
        if col in games.columns:
            return pd.to_numeric(games[col], errors="coerce")
        return pd.Series(np.nan, index=games.index)

    hy, ay, hr, ar = _card("hy"), _card("ay"), _card("hr"), _card("ar")
    home = base.assign(
        team=games["home"], opp=games["away"], is_home=1,
        gf=games["fthg"], ga=games["ftag"], shots_f=games["hs"], shots_a=games["as_"],
        sot_f=games["hst"], sot_a=games["ast"], xgf=games["hxg"], xga=games["axg"],
        yellows=hy, reds=hr,
    )
    away = base.assign(
        team=games["away"], opp=games["home"], is_home=0,
        gf=games["ftag"], ga=games["fthg"], shots_f=games["as_"], shots_a=games["hs"],
        sot_f=games["ast"], sot_a=games["hst"], xgf=games["axg"], xga=games["hxg"],
        yellows=ay, reds=ar,
    )
    long = pd.concat([home, away], ignore_index=True)
    gd = long["gf"] - long["ga"]
    long["points"] = np.select([gd > 0, gd == 0, gd < 0], [3.0, 1.0, 0.0], default=np.nan)
    for col in ("yellows", "reds"):
        long[col] = pd.to_numeric(long[col], errors="coerce")
    return long.sort_values(["team", "kickoff"]).reset_index(drop=True)


def _shifted_rolling(grouped, col: str, window: int) -> pd.Series:
    return grouped[col].transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())


def compute(games: pd.DataFrame) -> pd.DataFrame:
    """Returns per-match features with home_/away_ prefixes, indexed by match_id."""
    long = team_long(games)
    g = long.groupby("team", sort=False)
    feats = long[["match_id", "team", "is_home"]].copy()

    for w in WINDOWS:
        for col in ROLL_STATS:
            feats[f"{col}_l{w}"] = _shifted_rolling(g, col, w)

    # Venue-specific form: home team's recent home games, away team's recent away games.
    gv = long.groupby(["team", "is_home"], sort=False)
    for col in VENUE_STATS:
        feats[f"venue_{col}_l5"] = gv[col].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())

    gs = long.groupby(["team", "season"], sort=False)
    feats["season_ppg"] = gs["points"].transform(lambda s: s.shift(1).expanding().mean())
    feats["season_games"] = gs["points"].transform(lambda s: s.shift(1).notna().cumsum())
    feats["rest_days"] = g["kickoff"].diff().dt.total_seconds().div(86400).clip(upper=21)

    home = feats[feats["is_home"] == 1].drop(columns=["is_home"]).set_index("match_id")
    away = feats[feats["is_home"] == 0].drop(columns=["is_home"]).set_index("match_id")
    return home.drop(columns="team").add_prefix("home_").join(away.drop(columns="team").add_prefix("away_"))
