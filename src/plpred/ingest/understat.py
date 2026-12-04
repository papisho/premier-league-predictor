"""Understat: per-match expected goals (xG) for EPL seasons since 2014-15.

Understat is occasionally down or changes its page layout, so every failure here is
non-fatal: the pipeline falls back to xG from football-data.co.uk (2026-27 onwards)
and to shot-based features.
"""
from __future__ import annotations

import json
import logging

import pandas as pd
import requests

from plpred.config import HTTP_HEADERS, RAW_DIR, current_season_start
from plpred.teams import canonical

log = logging.getLogger(__name__)

API_URL = "https://understat.com/getLeagueData/EPL/{season}"
FIRST_SEASON = 2014


def _fetch_season(season: int, offline: bool) -> list[dict] | None:
    cache = RAW_DIR / f"understat_{season}.json"
    if cache.exists() and (offline or season < current_season_start()):
        return json.loads(cache.read_text())
    if offline:
        return None
    headers = {**HTTP_HEADERS, "X-Requested-With": "XMLHttpRequest"}
    try:
        resp = requests.get(API_URL.format(season=season), headers=headers, timeout=30)
        resp.raise_for_status()
        matches = resp.json()["dates"]
    except (requests.RequestException, ValueError, KeyError) as exc:
        log.warning("Understat %s unavailable (%s)", season, type(exc).__name__)
        return json.loads(cache.read_text()) if cache.exists() else None
    cache.write_text(json.dumps(matches))
    return matches


def load_xg() -> pd.DataFrame:
    rows = []
    offline = False
    for season in range(FIRST_SEASON, current_season_start() + 1):
        matches = _fetch_season(season, offline)
        if not matches:
            offline = True
            continue
        for m in matches:
            if not m.get("isResult"):
                continue
            rows.append({
                "date": pd.Timestamp(m["datetime"]).normalize(),
                "home": canonical(m["h"]["title"]),
                "away": canonical(m["a"]["title"]),
                "us_hxg": float(m["xG"]["h"]),
                "us_axg": float(m["xG"]["a"]),
            })
    if not rows:
        return pd.DataFrame(columns=["date", "home", "away", "us_hxg", "us_axg"])
    return pd.DataFrame(rows)
