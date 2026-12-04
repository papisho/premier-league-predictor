"""Feature table for every completed match and upcoming fixture."""
from __future__ import annotations

import pandas as pd

from plpred import db
from plpred.features import elo, form, odds

OUTCOMES = ["H", "D", "A"]


def build(matches: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
    fixtures = fixtures[~fixtures["match_id"].isin(matches["match_id"])] if not fixtures.empty else fixtures
    games = pd.concat(
        [matches.assign(is_fixture=False), fixtures.assign(is_fixture=True)], ignore_index=True
    ).sort_values(["kickoff", "home"]).reset_index(drop=True)
    for col in ["fthg", "ftag", "hs", "as_", "hst", "ast", "hxg", "axg"]:
        games[col] = pd.to_numeric(games[col], errors="coerce")

    games = games.join(elo.compute(games))
    games["elo_diff"] = games["elo_home"] - games["elo_away"]
    games = games.join(form.compute(games), on="match_id")

    prev_teams = games.groupby("season").apply(lambda d: set(d["home"]) | set(d["away"]), include_groups=False)
    def promoted(team: str, season: int) -> int:
        return int(season - 1 in prev_teams.index and team not in prev_teams[season - 1])
    games["home_promoted"] = [promoted(t, s) for t, s in zip(games["home"], games["season"])]
    games["away_promoted"] = [promoted(t, s) for t, s in zip(games["away"], games["season"])]

    games = odds.add_features(games)
    games["target"] = games["ftr"].map({k: i for i, k in enumerate(OUTCOMES)})
    return games


FEATURE_COLUMNS_BASE = ["elo_home", "elo_away", "elo_diff", "home_promoted", "away_promoted"]
ODDS_FEATURES = ["book_p_h", "book_p_d", "book_p_a", "book_p_over25"]


def form_columns(df: pd.DataFrame) -> list[str]:
    prefixes = tuple(f"{side}_{stat}" for side in ("home", "away") for stat in form.ROLL_STATS + ["venue_", "season_", "rest_"])
    return [c for c in df.columns if c.startswith(prefixes)]


MIN_COVERAGE = 0.5


def feature_columns(train: pd.DataFrame, use_odds: bool = True) -> list[str]:
    """Columns a model may use, given its training rows.

    A feature that is mostly missing in training (e.g. xG, which only exists for recent
    seasons) gets imputed almost everywhere, and the few real values then look like
    extreme outliers at prediction time. Such columns are dropped until coverage improves.
    """
    cols = FEATURE_COLUMNS_BASE + form_columns(train)
    for side in ("home", "away"):
        cols.append(f"{side}_gd_l5")
    if use_odds:
        cols += ODDS_FEATURES
    cols = list(dict.fromkeys(cols))
    coverage = train[cols].notna().mean()
    return [c for c in cols if coverage[c] >= MIN_COVERAGE]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    for side in ("home", "away"):
        df[f"{side}_gd_l5"] = df[f"{side}_gf_l5"] - df[f"{side}_ga_l5"]
    return df


def run() -> pd.DataFrame:
    matches = db.read_table("matches")
    fixtures = db.read_table("fixtures") if db.table_exists("fixtures") else matches.head(0)
    df = add_derived(build(matches, fixtures))
    db.write_table("features", df)
    return df
