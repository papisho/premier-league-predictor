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
