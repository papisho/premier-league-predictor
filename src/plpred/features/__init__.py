"""Feature table for every completed match and upcoming fixture."""
from __future__ import annotations

import numpy as np
import pandas as pd

from plpred import db, history
from plpred.features import elo, form, odds, surprise

OUTCOMES = ["H", "D", "A"]


def build(matches: pd.DataFrame, fixtures: pd.DataFrame, past_forecasts: pd.DataFrame | None = None) -> pd.DataFrame:
    fixtures = fixtures[~fixtures["match_id"].isin(matches["match_id"])] if not fixtures.empty else fixtures
    games = pd.concat(
        [matches.assign(is_fixture=False), fixtures.assign(is_fixture=True)], ignore_index=True
    ).sort_values(["kickoff", "home"]).reset_index(drop=True)
    for col in ["fthg", "ftag", "hs", "as_", "hst", "ast", "hxg", "axg", "hy", "ay", "hr", "ar"]:
        if col in games.columns:
            games[col] = pd.to_numeric(games[col], errors="coerce")
        else:
            games[col] = np.nan

    games = games.join(elo.compute(games))
    games["elo_diff"] = games["elo_home"] - games["elo_away"]
    games = games.join(form.compute(games), on="match_id")

    prev_teams = games.groupby("season").apply(lambda d: set(d["home"]) | set(d["away"]), include_groups=False)
    def promoted(team: str, season: int) -> int:
        return int(season - 1 in prev_teams.index and team not in prev_teams[season - 1])
    games["home_promoted"] = [promoted(t, s) for t, s in zip(games["home"], games["season"])]
    games["away_promoted"] = [promoted(t, s) for t, s in zip(games["away"], games["season"])]

    games = odds.add_lagged_movement(odds.add_features(games))
    games = games.join(surprise.compute(games, past_forecasts), on="match_id")
    games["target"] = games["ftr"].map({k: i for i, k in enumerate(OUTCOMES)})
    return games


FEATURE_COLUMNS_BASE = ["elo_home", "elo_away", "elo_diff", "home_promoted", "away_promoted"]
ODDS_FEATURES = ["book_p_h", "book_p_d", "book_p_a", "book_p_over25"]
# home_move_l5 / away_move_l5 are computed for research and the closing-line
# benchmark, but walk-forward tests showed they did not improve RPS, so they are
# not in the production feature list.


def form_columns(df: pd.DataFrame) -> list[str]:
    prefixes = tuple(f"{side}_{stat}" for side in ("home", "away") for stat in form.ROLL_STATS + ["venue_", "season_", "rest_"])
    return [c for c in df.columns if c.startswith(prefixes)]


# Whether the match model uses the surprise features. Decided by `plpred feature-gate`
# (reports/feature_gate.csv); the Risk model uses them either way.
USE_SURPRISE = False

MIN_COVERAGE = 0.5
# Historical xG is ingested (2017+) and stored on matches, but walk-forward tests
# showed rolling xG form did not beat the previous feature set on 2019+ RPS.
# Keep the gate strict so those columns stay out of production until a future
# experiment proves a gain (e.g. a dedicated post-2017 model).
XG_MIN_COVERAGE = 0.5
XG_MIN_COUNT = 2000


def feature_columns(train: pd.DataFrame, use_odds: bool = True, use_surprise: bool | None = None) -> list[str]:
    """Columns a model may use, given its training rows.

    Sparse features are dropped until they have enough non-null training values that
    median imputation and scaling stay well-behaved at prediction time.
    """
    cols = FEATURE_COLUMNS_BASE + form_columns(train)
    for side in ("home", "away"):
        cols.append(f"{side}_gd_l5")
    if use_odds:
        cols += ODDS_FEATURES
    if USE_SURPRISE if use_surprise is None else use_surprise:
        cols += surprise.BOOK_SURPRISE + surprise.MODEL_SURPRISE
    cols = list(dict.fromkeys(c for c in cols if c in train.columns))
    coverage = train[cols].notna().mean()
    counts = train[cols].notna().sum()

    def keep(col: str) -> bool:
        if "xg" in col:
            return bool(coverage[col] >= XG_MIN_COVERAGE and counts[col] >= XG_MIN_COUNT)
        return bool(coverage[col] >= MIN_COVERAGE)

    return [c for c in cols if keep(c)]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    for side in ("home", "away"):
        df[f"{side}_gd_l5"] = df[f"{side}_gf_l5"] - df[f"{side}_ga_l5"]
    return df


def run() -> pd.DataFrame:
    matches = db.read_table("matches")
    fixtures = db.read_table("fixtures") if db.table_exists("fixtures") else matches.head(0)
    df = add_derived(build(matches, fixtures, history.load()))
    db.write_table("features", df)
    return df
