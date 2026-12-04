"""ClubElo ratings, used as an external cross-check for our own Elo implementation.

The model's Elo feature is computed in plpred.features.elo from match results, so it is
always available and leak-free. ClubElo is optional and its outages are non-fatal.
"""
from __future__ import annotations

import io
import logging

import pandas as pd
import requests

from plpred.config import HTTP_HEADERS, RAW_DIR

log = logging.getLogger(__name__)

API_URL = "http://api.clubelo.com/{team}"

# ClubElo uses its own short names without spaces.
CLUBELO_NAMES = {
    "Man United": "ManUnited", "Man City": "ManCity", "Nott'm Forest": "Forest",
    "West Ham": "WestHam", "West Brom": "WestBrom", "Aston Villa": "AstonVilla",
    "Crystal Palace": "CrystalPalace", "Sheffield United": "SheffieldUnited",
}


def load_ratings(teams: list[str]) -> pd.DataFrame:
    frames = []
    for team in teams:
        cache = RAW_DIR / f"clubelo_{team.replace(' ', '_').replace(chr(39), '')}.csv"
        name = CLUBELO_NAMES.get(team, team.replace(" ", ""))
        try:
            resp = requests.get(API_URL.format(team=name), headers=HTTP_HEADERS, timeout=10)
            resp.raise_for_status()
            cache.write_bytes(resp.content)
            content = resp.content
        except requests.RequestException as exc:
            if not cache.exists():
                log.warning("ClubElo unavailable (%s); skipping", type(exc).__name__)
                return pd.DataFrame(columns=["team", "date_from", "date_to", "clubelo"])
            content = cache.read_bytes()
        df = pd.read_csv(io.BytesIO(content))
        if df.empty or "Elo" not in df.columns:
            continue
        frames.append(pd.DataFrame({
            "team": team,
            "date_from": pd.to_datetime(df["From"]),
            "date_to": pd.to_datetime(df["To"]),
            "clubelo": df["Elo"],
        }))
    if not frames:
        return pd.DataFrame(columns=["team", "date_from", "date_to", "clubelo"])
    return pd.concat(frames, ignore_index=True)
