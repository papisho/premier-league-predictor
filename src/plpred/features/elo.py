"""Pre-match Elo ratings computed sequentially from results (so each value only uses past games)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EloParams:
    k: float = 20.0
    home_advantage: float = 60.0
    season_regression: float = 0.2  # pull toward the league mean between seasons
    base: float = 1500.0
    promoted_fallback: float = 1400.0


def expected_home(r_home: float, r_away: float, hfa: float) -> float:
    return 1.0 / (1.0 + 10 ** (-(r_home + hfa - r_away) / 400.0))


def _mov_multiplier(goal_diff: float, elo_gap: float) -> float:
    """FiveThirtyEight-style margin-of-victory multiplier, damped for favourites winning big."""
    return np.log(abs(goal_diff) + 1) * (2.2 / (elo_gap * 0.001 + 2.2)) if goal_diff else 1.0


def compute(games: pd.DataFrame, params: EloParams = EloParams()) -> pd.DataFrame:
    """games: rows sorted by kickoff with season, home, away, fthg, ftag (NaN for unplayed).

    Returns elo_home, elo_away (ratings before kickoff) aligned to games.index.
    Unplayed fixtures receive current ratings and do not update them.
    """
    games = games.sort_values("kickoff")
    ratings: dict[str, float] = {}
    season_teams = games.groupby("season")["home"].agg(lambda s: set(s)).to_dict()
    for season, teams in season_teams.items():
        season_teams[season] = teams | set(games.loc[games["season"] == season, "away"])

    out_home = np.empty(len(games))
    out_away = np.empty(len(games))
    current_season = None
    for i, row in enumerate(games.itertuples(index=False)):
        if row.season != current_season:
            prev_teams = season_teams.get(row.season - 1, set())
            teams = season_teams[row.season]
            relegated = [ratings[t] for t in prev_teams - teams if t in ratings]
            promoted_rating = float(np.mean(relegated)) if relegated else params.promoted_fallback
            if ratings:
                mean = float(np.mean([ratings[t] for t in prev_teams if t in ratings] or [params.base]))
                for t in list(ratings):
                    ratings[t] = ratings[t] * (1 - params.season_regression) + mean * params.season_regression
            for t in teams - prev_teams:
                ratings[t] = promoted_rating if prev_teams else params.base
            current_season = row.season

        rh, ra = ratings[row.home], ratings[row.away]
        out_home[i], out_away[i] = rh, ra
        if np.isnan(row.fthg) or np.isnan(row.ftag):
            continue
        exp = expected_home(rh, ra, params.home_advantage)
        gd = row.fthg - row.ftag
        score = 1.0 if gd > 0 else 0.5 if gd == 0 else 0.0
        winner_gap = (rh + params.home_advantage - ra) if gd > 0 else (ra - rh - params.home_advantage)
        delta = params.k * _mov_multiplier(gd, winner_gap if gd else 0.0) * (score - exp)
        ratings[row.home] = rh + delta
        ratings[row.away] = ra - delta

    return pd.DataFrame({"elo_home": out_home, "elo_away": out_away}, index=games.index)
