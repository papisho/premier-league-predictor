"""Fantasy Premier League API: fixtures, gameweeks and player availability (injuries/suspensions).

The API only exposes the *current* availability, so each run saves a dated snapshot.
Over time those snapshots become a historical injury dataset the model can train on.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import pandas as pd
import requests

from plpred.config import HTTP_HEADERS, RAW_DIR
from plpred.teams import canonical

log = logging.getLogger(__name__)

BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"


def _get(url: str):
    resp = requests.get(url, headers=HTTP_HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (fixtures, players, events). All empty if the API is unreachable."""
    try:
        boot = _get(BOOTSTRAP_URL)
        fixtures = _get(FIXTURES_URL)
    except (requests.RequestException, ValueError) as exc:
        log.warning("FPL API unavailable (%s)", type(exc).__name__)
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    teams = {t["id"]: canonical(t["name"]) for t in boot["teams"]}
    fx = pd.DataFrame([
        {
            "gameweek": f["event"],
            "kickoff_utc": pd.Timestamp(f["kickoff_time"]) if f["kickoff_time"] else pd.NaT,
            "home": teams[f["team_h"]],
            "away": teams[f["team_a"]],
            "finished": bool(f["finished"]),
            # FPL keeps finished=False until bonus points; provisional is full time.
            "finished_provisional": bool(f.get("finished_provisional")),
            "minutes": int(f["minutes"]) if f.get("minutes") is not None else None,
            "fthg": f.get("team_h_score"),
            "ftag": f.get("team_a_score"),
            "home_difficulty": f["team_h_difficulty"],
            "away_difficulty": f["team_a_difficulty"],
        }
        for f in fixtures
    ])

    events = pd.DataFrame([
        {
            "gameweek": e["id"],
            "name": e.get("name") or f"Gameweek {e['id']}",
            "deadline_utc": pd.Timestamp(e["deadline_time"]) if e.get("deadline_time") else pd.NaT,
            "is_current": bool(e.get("is_current")),
            "is_next": bool(e.get("is_next")),
            "finished": bool(e.get("finished")),
        }
        for e in boot.get("events", [])
    ])

    snapshot_at = datetime.now(timezone.utc).replace(microsecond=0)
    players = pd.DataFrame([
        {
            "snapshot_at": snapshot_at,
            "player": f"{p['first_name']} {p['second_name']}",
            "web_name": p["web_name"],
            "team": teams[p["team"]],
            "position": {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}.get(p["element_type"], "?"),
            "status": p["status"],
            "chance_next_round": p["chance_of_playing_next_round"],
            "news": p["news"],
            "minutes": p["minutes"],
            "total_points": p["total_points"],
            "price": p["now_cost"] / 10,
        }
        for p in boot["elements"]
    ])
    snap_dir = RAW_DIR / "fpl_snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    players.to_csv(snap_dir / f"players_{snapshot_at:%Y%m%dT%H%M}.csv", index=False)
    return fx, players, events


def completed_results(fpl_fx: pd.DataFrame, season: int) -> pd.DataFrame:
    """Full-time results from FPL for grading when football-data.co.uk lags.

    Uses finished_provisional / finished plus both scores (minutes usually 90 after FT).
    """
    if fpl_fx is None or fpl_fx.empty:
        return pd.DataFrame()
    done = fpl_fx.copy()
    provisional = done["finished_provisional"] if "finished_provisional" in done.columns else False
    finished = done["finished"] if "finished" in done.columns else False
    done = done[(provisional.astype(bool) | finished.astype(bool))].copy()
    done = done[done["fthg"].notna() & done["ftag"].notna()]
    if done.empty:
        return pd.DataFrame()
    kick = pd.to_datetime(done["kickoff_utc"], utc=True, errors="coerce")
    kickoff = kick.dt.tz_convert("Europe/London").dt.tz_localize(None)
    fthg = pd.to_numeric(done["fthg"], errors="coerce")
    ftag = pd.to_numeric(done["ftag"], errors="coerce")
    ftr = pd.Series("D", index=done.index, dtype=object)
    ftr = ftr.mask(fthg > ftag, "H").mask(fthg < ftag, "A")
    out = pd.DataFrame({
        "match_id": kickoff.dt.strftime("%Y%m%d") + "_" + done["home"].astype(str) + "_" + done["away"].astype(str),
        "season": season,
        "date": kickoff.dt.normalize(),
        "kickoff": kickoff,
        "home": done["home"].to_numpy(),
        "away": done["away"].to_numpy(),
        "fthg": fthg.to_numpy(float),
        "ftag": ftag.to_numpy(float),
        "ftr": ftr.to_numpy(),
        "gameweek": pd.to_numeric(done["gameweek"], errors="coerce").astype("Int64").to_numpy(),
    })
    return out.dropna(subset=["home", "away", "ftr"]).drop_duplicates(["season", "home", "away"], keep="last")
