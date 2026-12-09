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


def _upsert_results(matches: pd.DataFrame, results: pd.DataFrame, label: str) -> pd.DataFrame:
    """Fill missing FTR on existing rows and append brand-new finished matches."""
    if matches.empty or results is None or results.empty:
        return matches
    need = ["season", "home", "away", "fthg", "ftag", "ftr"]
    if any(c not in results.columns for c in need):
        return matches
    out = matches.copy()
    key = ["season", "home", "away"]
    patch = results[key + ["fthg", "ftag", "ftr"]].rename(
        columns={"fthg": "fthg_src", "ftag": "ftag_src", "ftr": "ftr_src"}
    )
    out = out.merge(patch, on=key, how="left")
    missing = out["ftr"].isna() & out["ftr_src"].notna()
    if missing.any():
        out.loc[missing, "ftr"] = out.loc[missing, "ftr_src"]
        out.loc[missing, "fthg"] = out.loc[missing, "fthg_src"]
        out.loc[missing, "ftag"] = out.loc[missing, "ftag_src"]
        log.info("filled %d results from %s", int(missing.sum()), label)
    out = out.drop(columns=["fthg_src", "ftag_src", "ftr_src"], errors="ignore")

    have = set(zip(out["season"].tolist(), out["home"].tolist(), out["away"].tolist()))
    extra = results[~results.apply(lambda r: (r["season"], r["home"], r["away"]) in have, axis=1)].copy()
    if not extra.empty:
        for col in out.columns:
            if col not in extra.columns:
                extra[col] = pd.NA
        out = pd.concat([out, extra[out.columns]], ignore_index=True)
        log.info("appended %d results from %s", len(extra), label)
    return out


def merge_fpl_results(matches: pd.DataFrame, fpl_fx: pd.DataFrame) -> pd.DataFrame:
    """Fill / append full-time results from FPL when football-data.co.uk is behind."""
    if matches.empty or fpl_fx is None or fpl_fx.empty:
        return matches
    season = int(matches["season"].max())
    return _upsert_results(matches, fpl.completed_results(fpl_fx, season), "FPL")


def merge_org_results(matches: pd.DataFrame, org: pd.DataFrame) -> pd.DataFrame:
    """Fill / append finished matches from football-data.org when available."""
    if matches.empty or org is None or org.empty or "ftr" not in org.columns:
        return matches
    finished = org[org["ftr"].notna()].copy()
    return _upsert_results(matches, finished, "football-data.org")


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
    if not fpl_fx.empty:
        matches = merge_fpl_results(matches, fpl_fx)
    org = football_data_org.load_matches() if not skip_optional else pd.DataFrame()
    if not org.empty:
        matches = merge_org_results(matches, org)

    if not fixtures.empty:
        fixtures = fixtures[~fixtures["match_id"].isin(matches["match_id"])]

    # Always top up upcoming fixtures from FPL (football-data fixtures.csv is often thin/stale).
    if not fpl_fx.empty:
        still_open = ~(
            fpl_fx.get("finished", False).astype(bool)
            | fpl_fx.get("finished_provisional", False).astype(bool)
        )
        upcoming = fpl_fx[still_open & fpl_fx["kickoff_utc"].notna()].copy()
        if not upcoming.empty:
            upcoming = upcoming.copy()
            upcoming["kickoff"] = upcoming["kickoff_utc"].dt.tz_convert("Europe/London").dt.tz_localize(None)
            upcoming["date"] = upcoming["kickoff"].dt.normalize()
            upcoming["season"] = int(matches["season"].max())
            upcoming["match_id"] = (
                upcoming["date"].dt.strftime("%Y%m%d") + "_" + upcoming["home"] + "_" + upcoming["away"]
            )
            fpl_upcoming = upcoming[["match_id", "season", "date", "kickoff", "home", "away", "gameweek"]]
            if fixtures.empty:
                log.info("using FPL schedule for %d upcoming fixtures", len(fpl_upcoming))
                fixtures = fpl_upcoming
            else:
                have = set(fixtures["match_id"])
                extra = fpl_upcoming[~fpl_upcoming["match_id"].isin(have)]
                if not extra.empty:
                    fixtures = pd.concat([fixtures, extra], ignore_index=True)
                    log.info("added %d FPL fixtures missing from football-data", len(extra))

    # Drop fixtures that already have a result (same match_id or same teams+date).
    # Do NOT drop on home/away alone — those pairs replay later in the season.
    if not fixtures.empty and not matches.empty:
        finished = matches[matches["ftr"].notna()].copy()
        if not finished.empty:
            fixtures = fixtures[~fixtures["match_id"].isin(set(finished["match_id"]))]
            if "date" in fixtures.columns and "date" in finished.columns:
                fin_keys = set(zip(
                    finished["home"], finished["away"],
                    pd.to_datetime(finished["date"]).dt.normalize(),
                ))
                keep = [
                    (r.home, r.away, pd.Timestamp(r.date).normalize()) not in fin_keys
                    for r in fixtures.itertuples()
                ]
                fixtures = fixtures.loc[keep]

    fixtures = football_data_org.enrich_fixtures(fixtures, org)
    fixtures = football_data_org.dedupe_fixtures(fixtures)
    fixtures = attach_gameweek(fixtures, fpl_fx, org)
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
