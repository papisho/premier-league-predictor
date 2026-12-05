"""Ingest every source into DuckDB.

Tables written: matches, fixtures, understat_xg, clubelo, fpl_fixtures, fpl_players, fpl_events.
"""
from __future__ import annotations

import logging

import pandas as pd

from plpred import db
from plpred.gameweek import attach_gameweek
from plpred.ingest import clubelo, football_data, football_data_org, fpl, understat

log = logging.getLogger(__name__)


def merge_xg(matches: pd.DataFrame, xg: pd.DataFrame) -> pd.DataFrame:
    """xG priority: football-data.co.uk columns, then Understat. Joined on date and teams."""
    if xg.empty:
        matches["xg_source"] = matches["hxg"].notna().map({True: "football-data", False: None})
        return matches
    merged = matches.merge(xg, on=["date", "home", "away"], how="left")
    merged["xg_source"] = None
    merged.loc[merged["hxg"].notna(), "xg_source"] = "football-data"
    use_us = merged["hxg"].isna() & merged["us_hxg"].notna()
    merged.loc[use_us, "xg_source"] = "understat"
    merged["hxg"] = merged["hxg"].fillna(merged["us_hxg"])
    merged["axg"] = merged["axg"].fillna(merged["us_axg"])
    return merged.drop(columns=["us_hxg", "us_axg"])


def run(skip_optional: bool = False) -> dict[str, int]:
    football_data.download_seasons()
    matches = football_data.load_results()
    fixtures = football_data.load_fixtures()

    xg = pd.DataFrame(columns=["date", "home", "away", "us_hxg", "us_axg"])
    elo = pd.DataFrame(columns=["team", "date_from", "date_to", "clubelo"])
    fpl_fx, fpl_players, fpl_events = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    if not skip_optional:
        xg = understat.load_xg()
        current_teams = sorted(set(matches.loc[matches["season"] == matches["season"].max(), "home"]))
        elo = clubelo.load_ratings(current_teams)
        fpl_fx, fpl_players, fpl_events = fpl.load()

    matches = merge_xg(matches, xg)
    org = football_data_org.load_matches() if not skip_optional else pd.DataFrame()
    if not fixtures.empty:
        fixtures = fixtures[~fixtures["match_id"].isin(matches["match_id"])]
    elif not fpl_fx.empty:
        log.info("football-data fixtures empty; falling back to FPL schedule")
        upcoming = fpl_fx[~fpl_fx["finished"] & fpl_fx["kickoff_utc"].notna()].copy()
        upcoming["kickoff"] = upcoming["kickoff_utc"].dt.tz_convert("Europe/London").dt.tz_localize(None)
        upcoming["date"] = upcoming["kickoff"].dt.normalize()
        upcoming["season"] = matches["season"].max()
        upcoming["match_id"] = upcoming["date"].dt.strftime("%Y%m%d") + "_" + upcoming["home"] + "_" + upcoming["away"]
        fixtures = upcoming[["match_id", "season", "date", "kickoff", "home", "away", "gameweek"]].copy()
    fixtures = football_data_org.enrich_fixtures(fixtures, org)
    fixtures = attach_gameweek(fixtures, fpl_fx, org)
    # Also tag current-season results so open-GW grading can use match tables if needed.
    if not fpl_fx.empty:
        season_mask = matches["season"] == matches["season"].max()
        tagged = attach_gameweek(matches.loc[season_mask].copy(), fpl_fx, org)
        matches = matches.copy()
        if "gameweek" not in matches.columns:
            matches["gameweek"] = pd.Series(pd.NA, index=matches.index, dtype="Int64")
        matches.loc[season_mask, "gameweek"] = tagged["gameweek"].to_numpy()

    if matches.empty:
        raise RuntimeError("No match results ingested")
    if fixtures.empty:
        fixtures = matches.head(0)
        if "gameweek" not in fixtures.columns:
            fixtures["gameweek"] = pd.Series(dtype="Int64")
    db.write_table("matches", matches)
    db.write_table("fixtures", fixtures)
    counts = {"matches": len(matches), "fixtures": len(fixtures)}

    # An outage of an optional source must not wipe the copy saved by a previous run.
    optional = {
        "understat_xg": xg, "clubelo": elo, "fpl_fixtures": fpl_fx, "fpl_players": fpl_players,
        "fpl_events": fpl_events, "football_data_org": org,
    }
    for name, df in optional.items():
        if not df.empty:
            db.write_table(name, df)
        counts[name] = len(df)
    return counts
