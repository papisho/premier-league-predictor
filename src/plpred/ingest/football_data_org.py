"""football-data.org free API: fixtures and results backup for the current EPL season.

Requires FOOTBALL_DATA_ORG_TOKEN in the environment (GitHub Actions secret or local .env).
Without the token this module is a no-op.
"""
from __future__ import annotations

import json
import logging
import os

import pandas as pd
import requests

from plpred.config import HTTP_HEADERS, RAW_DIR, ROOT, season_start_year
from plpred.teams import canonical

log = logging.getLogger(__name__)

API_URL = "https://api.football-data.org/v4/competitions/PL/matches"
TOKEN_ENV = "FOOTBALL_DATA_ORG_TOKEN"


def _load_dotenv() -> None:
    path = ROOT / ".env"
    if not path.exists() or os.environ.get(TOKEN_ENV):
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def token() -> str | None:
    _load_dotenv()
    value = os.environ.get(TOKEN_ENV, "").strip()
    return value or None


def load_matches() -> pd.DataFrame:
    """Current-season PL matches from football-data.org, or empty if no token / API failure."""
    key = token()
    if not key:
        log.info("%s not set; skipping football-data.org", TOKEN_ENV)
        return pd.DataFrame()

    try:
        resp = requests.get(
            API_URL,
            headers={**HTTP_HEADERS, "X-Auth-Token": key},
            timeout=30,
        )
        resp.raise_for_status()
        payload = resp.json()
    except (requests.RequestException, ValueError) as exc:
        log.warning("football-data.org unavailable (%s)", type(exc).__name__)
        return pd.DataFrame()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "football_data_org_pl.json").write_text(json.dumps(payload), encoding="utf-8")

    rows = []
    for m in payload.get("matches", []):
        home = canonical(m["homeTeam"]["name"])
        away = canonical(m["awayTeam"]["name"])
        kickoff = pd.Timestamp(m["utcDate"])
        if kickoff.tzinfo is not None:
            kickoff = kickoff.tz_convert("Europe/London").tz_localize(None)
        date = kickoff.normalize()
        score = m.get("score", {}).get("fullTime", {}) or {}
        fthg, ftag = score.get("home"), score.get("away")
        finished = m.get("status") == "FINISHED" and fthg is not None and ftag is not None
        rows.append({
            "match_id": f"{date:%Y%m%d}_{home}_{away}",
            "season": season_start_year(date.date()),
            "date": date,
            "kickoff": kickoff,
            "home": home,
            "away": away,
            "fthg": float(fthg) if finished else None,
            "ftag": float(ftag) if finished else None,
            "ftr": ("H" if fthg > ftag else "D" if fthg == ftag else "A") if finished else None,
            "status": m.get("status"),
            "matchday": m.get("matchday"),
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def enrich_fixtures(fixtures: pd.DataFrame, org: pd.DataFrame) -> pd.DataFrame:
    """Fill missing upcoming fixtures from football-data.org when football-data.co.uk is thin."""
    if org.empty:
        return fixtures
    upcoming = org[org["ftr"].isna() & org["kickoff"].notna()].copy()
    if fixtures.empty:
        return upcoming.drop(columns=["fthg", "ftag", "ftr", "status", "matchday"], errors="ignore")
    have = set(fixtures["match_id"])
    extra = upcoming[~upcoming["match_id"].isin(have)]
    if extra.empty:
        # Prefer org kickoff times when we already have the fixture but no useful time.
        merged = fixtures.merge(
            upcoming[["home", "away", "kickoff", "matchday"]],
            on=["home", "away"], how="left", suffixes=("", "_org"),
        )
        if "kickoff_org" in merged.columns:
            merged["kickoff"] = merged["kickoff"].fillna(merged["kickoff_org"])
            merged = merged.drop(columns=["kickoff_org", "matchday"], errors="ignore")
        return merged
    cols = [c for c in fixtures.columns if c in extra.columns]
    return pd.concat([fixtures, extra[cols]], ignore_index=True).drop_duplicates("match_id")
