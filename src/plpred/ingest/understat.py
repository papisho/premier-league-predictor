"""Expected goals (xG) for EPL matches.

Primary source: xGTables free Understat CSV mirrors (2017-18 onward), which stay
available when understat.com is down. Live Understat JSON remains a fallback.
football-data.co.uk HxG/AxG for the current season is merged later in ingest.
"""
from __future__ import annotations

import io
import json
import logging

import pandas as pd
import requests

from plpred.config import HTTP_HEADERS, RAW_DIR, current_season_start
from plpred.teams import canonical

log = logging.getLogger(__name__)

XGTABLES_INDEX = "https://www.xgtables.io/history/index.json"
XGTABLES_FIXTURES = "https://www.xgtables.io/history/epl/{season}/fixtures.csv"
UNDERSTAT_API = "https://understat.com/getLeagueData/EPL/{season}"
FIRST_XGTABLES = 2017
FIRST_UNDERSTAT = 2014


def _from_xgtables() -> pd.DataFrame:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    try:
        index = requests.get(XGTABLES_INDEX, headers=HTTP_HEADERS, timeout=30).json()
        seasons = sorted(
            s["season"] for s in index.get("seasons", [])
            if s.get("league") == "epl" and s["season"] >= FIRST_XGTABLES
        )
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        log.warning("xGTables index unavailable (%s); scanning known seasons", type(exc).__name__)
        seasons = list(range(FIRST_XGTABLES, current_season_start()))

    rows = []
    for season in seasons:
        cache = RAW_DIR / f"xgtables_epl_{season}.csv"
        if cache.exists() and season < current_season_start():
            text = cache.read_text(encoding="utf-8")
        else:
            try:
                resp = requests.get(XGTABLES_FIXTURES.format(season=season), headers=HTTP_HEADERS, timeout=60)
                resp.raise_for_status()
                text = resp.text
                cache.write_text(text, encoding="utf-8")
            except requests.RequestException as exc:
                log.warning("xGTables %s unavailable (%s)", season, type(exc).__name__)
                if cache.exists():
                    text = cache.read_text(encoding="utf-8")
                else:
                    continue
        df = pd.read_csv(io.StringIO(text))
        if df.empty:
            continue
        # Prefer the published Understat match totals when present.
        hxg = df["home_published_xg"] if "home_published_xg" in df.columns else df["home_xg"]
        axg = df["away_published_xg"] if "away_published_xg" in df.columns else df["away_xg"]
        if "totals_unreliable" in df.columns:
            hxg = hxg.where(~df["totals_unreliable"].astype(bool))
            axg = axg.where(~df["totals_unreliable"].astype(bool))
        part = pd.DataFrame({
            "date": pd.to_datetime(df["date"]).dt.normalize(),
            "home": df["home"].map(canonical),
            "away": df["away"].map(canonical),
            "us_hxg": pd.to_numeric(hxg, errors="coerce"),
            "us_axg": pd.to_numeric(axg, errors="coerce"),
        }).dropna(subset=["us_hxg", "us_axg"])
        rows.append(part)
        log.info("xGTables season %s: %d matches", season, len(part))
    if not rows:
        return pd.DataFrame(columns=["date", "home", "away", "us_hxg", "us_axg"])
    return pd.concat(rows, ignore_index=True)


def _from_understat_api() -> pd.DataFrame:
    rows = []
    offline = False
    for season in range(FIRST_UNDERSTAT, current_season_start() + 1):
        cache = RAW_DIR / f"understat_{season}.json"
        matches = None
        if cache.exists() and (offline or season < current_season_start()):
            matches = json.loads(cache.read_text())
        elif not offline:
            try:
                resp = requests.get(
                    UNDERSTAT_API.format(season=season),
                    headers={**HTTP_HEADERS, "X-Requested-With": "XMLHttpRequest"},
                    timeout=30,
                )
                resp.raise_for_status()
                matches = resp.json()["dates"]
                cache.write_text(json.dumps(matches))
            except (requests.RequestException, ValueError, KeyError) as exc:
                log.warning("Understat API %s unavailable (%s)", season, type(exc).__name__)
                offline = True
                if cache.exists():
                    matches = json.loads(cache.read_text())
        if not matches:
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


def load_xg() -> pd.DataFrame:
    primary = _from_xgtables()
    if not primary.empty:
        return primary.drop_duplicates(["date", "home", "away"], keep="last")
    log.warning("xGTables empty; falling back to Understat API")
    return _from_understat_api().drop_duplicates(["date", "home", "away"], keep="last")
