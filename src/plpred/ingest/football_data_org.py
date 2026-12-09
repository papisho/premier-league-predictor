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


def _fixture_key(df: pd.DataFrame) -> pd.Series:
    """Date + teams identity after canonicalization (collapses Sunderland vs Sunderland AFC)."""
    date = pd.to_datetime(df["date"] if "date" in df.columns else df["kickoff"], errors="coerce").dt.normalize()
    home = df["home"].map(canonical)
    away = df["away"].map(canonical)
    return date.astype(str) + "|" + home + "|" + away


def enrich_fixtures(fixtures: pd.DataFrame, org: pd.DataFrame) -> pd.DataFrame:
    """Fill missing upcoming fixtures from football-data.org when football-data.co.uk is thin."""
    if org.empty:
        return fixtures
    upcoming = org[org["ftr"].isna() & org["kickoff"].notna()].copy()
    if fixtures.empty:
        out = upcoming.drop(columns=["fthg", "ftag", "ftr", "status", "matchday"], errors="ignore")
        return dedupe_fixtures(out)
    have = set(_fixture_key(fixtures))
    extra = upcoming.loc[~_fixture_key(upcoming).isin(have)]
    if extra.empty:
        # Prefer org kickoff times when we already have the fixture but no useful time.
        left = fixtures.assign(_h=fixtures["home"].map(canonical), _a=fixtures["away"].map(canonical))
        right = upcoming.assign(_h=upcoming["home"].map(canonical), _a=upcoming["away"].map(canonical))
        merged = left.merge(
            right[["_h", "_a", "kickoff", "matchday"]],
            on=["_h", "_a"], how="left", suffixes=("", "_org"),
        )
        if "kickoff_org" in merged.columns:
            merged["kickoff"] = merged["kickoff"].fillna(merged["kickoff_org"])
        merged = merged.drop(columns=["kickoff_org", "matchday", "_h", "_a"], errors="ignore")
        return dedupe_fixtures(merged)
    cols = [c for c in fixtures.columns if c in extra.columns]
    return dedupe_fixtures(pd.concat([fixtures, extra[cols]], ignore_index=True))


def dedupe_fixtures(fixtures: pd.DataFrame) -> pd.DataFrame:
    """One row per kickoff date + canonical home/away; prefer already-canonical spellings."""
    if fixtures is None or fixtures.empty:
        return fixtures
    out = fixtures.copy()
    out["home"] = out["home"].map(canonical)
    out["away"] = out["away"].map(canonical)
    date = pd.to_datetime(out["date"] if "date" in out.columns else out["kickoff"], errors="coerce").dt.normalize()
    out["date"] = date
    out["match_id"] = date.dt.strftime("%Y%m%d") + "_" + out["home"] + "_" + out["away"]
    out = out.drop_duplicates("match_id", keep="first")
    return out.reset_index(drop=True)
