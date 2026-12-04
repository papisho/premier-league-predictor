"""football-data.co.uk: results, match stats and bookmaker odds for every EPL season since 2000-01."""
from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from plpred.config import (
    HTTP_HEADERS,
    RAW_DIR,
    all_seasons,
    current_season_start,
    season_code,
)
from plpred.teams import canonical

log = logging.getLogger(__name__)

BASE_URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"

STAT_COLUMNS = {
    "FTHG": "fthg", "FTAG": "ftag", "FTR": "ftr",
    "HTHG": "hthg", "HTAG": "htag",
    "HS": "hs", "AS": "as_", "HST": "hst", "AST": "ast",
    "HC": "hc", "AC": "ac", "HF": "hf", "AF": "af",
    "HY": "hy", "AY": "ay", "HR": "hr", "AR": "ar",
    "HxG": "hxg", "AxG": "axg",
    "Referee": "referee",
}

# Market-average prices are preferred; older seasons fall back to the mean across individual books.
AVERAGE_PREFIXES = ["Avg", "BbAv"]
BOOK_PREFIXES = ["PS", "B365", "BW", "IW", "LB", "WH", "VC", "GB", "SB", "SJ", "BS", "BFD", "BV", "PP", "SKB"]
CLOSING_PREFIXES = ["AvgC", "PSC", "B365C"]


def _download(url: str, dest: Path, force: bool) -> Path:
    if dest.exists() and not force:
        return dest
    resp = requests.get(url, headers=HTTP_HEADERS, timeout=60)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def download_seasons(force_current: bool = True) -> list[Path]:
    """Past seasons are immutable and cached; the current season is re-downloaded every run."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    current = current_season_start()
    paths = []
    for start in all_seasons():
        code = season_code(start)
        dest = RAW_DIR / f"E0_{code}.csv"
        try:
            paths.append(_download(BASE_URL.format(code=code), dest, force=force_current and start == current))
        except requests.HTTPError as exc:
            log.warning("Season %s unavailable: %s", code, exc)
    return paths


def _read_csv(source: Path | bytes) -> pd.DataFrame:
    text = (source if isinstance(source, bytes) else source.read_bytes()).decode("latin-1")
    text = text.replace("ï»¿", "")
    lines = [ln for ln in text.splitlines() if ln.strip(", ")]
    # Some old seasons have rows with more fields than the header; pad the header so they're kept.
    header = lines[0].split(",")
    width = max(ln.count(",") + 1 for ln in lines)
    names = [h.strip() or f"Unnamed_{i}" for i, h in enumerate(header)]
    names += [f"Unnamed_x{i}" for i in range(width - len(names))]
    df = pd.read_csv(io.StringIO("\n".join(lines[1:])), names=names, header=None, low_memory=False)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    return df.dropna(subset=["HomeTeam", "AwayTeam"])


def _triple(df: pd.DataFrame, prefix: str) -> pd.DataFrame | None:
    cols = [f"{prefix}H", f"{prefix}D", f"{prefix}A"]
    if all(c in df.columns for c in cols):
        return df[cols].apply(pd.to_numeric, errors="coerce").set_axis(["h", "d", "a"], axis=1)
    return None


def _coalesce_odds(df: pd.DataFrame, preferred: list[str], fallback_mean: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=df.index, columns=["h", "d", "a"])
    for prefix in preferred:
        t = _triple(df, prefix)
        if t is not None:
            out = out.fillna(t)
    if fallback_mean:
        books = [t for p in fallback_mean if (t := _triple(df, p)) is not None]
        if books:
            out = out.fillna(pd.concat(books).groupby(level=0).mean())
    return out


def _first_present(df: pd.DataFrame, names: list[str]) -> pd.Series:
    out = pd.Series(np.nan, index=df.index)
    for n in names:
        if n in df.columns:
            out = out.fillna(pd.to_numeric(df[n], errors="coerce"))
    return out


def normalize(raw: pd.DataFrame, season: int | None) -> pd.DataFrame:
    df = pd.DataFrame(index=raw.index)
    date = pd.to_datetime(raw["Date"], dayfirst=True, format="mixed")
    time = raw["Time"].fillna("15:00") if "Time" in raw.columns else "15:00"
    df["date"] = date.dt.normalize()
    df["kickoff"] = pd.to_datetime(date.dt.strftime("%Y-%m-%d") + " " + pd.Series(time, index=raw.index).astype(str))
    df["season"] = season if season is not None else np.where(date.dt.month >= 8, date.dt.year, date.dt.year - 1)
    df["home"] = raw["HomeTeam"].map(canonical)
    df["away"] = raw["AwayTeam"].map(canonical)

    for src, dst in STAT_COLUMNS.items():
        if src in raw.columns:
            df[dst] = raw[src] if src in ("FTR", "Referee") else pd.to_numeric(raw[src], errors="coerce")
        else:
            df[dst] = None if src in ("FTR", "Referee") else np.nan

    pre = _coalesce_odds(raw, AVERAGE_PREFIXES, BOOK_PREFIXES)
    close = _coalesce_odds(raw, CLOSING_PREFIXES, [])
    df[["odds_h", "odds_d", "odds_a"]] = pre.values
    df[["odds_close_h", "odds_close_d", "odds_close_a"]] = close.values
    df["odds_over25"] = _first_present(raw, ["Avg>2.5", "BbAv>2.5", "B365>2.5", "P>2.5"])
    df["odds_under25"] = _first_present(raw, ["Avg<2.5", "BbAv<2.5", "B365<2.5", "P<2.5"])

    df["match_id"] = df["date"].dt.strftime("%Y%m%d") + "_" + df["home"] + "_" + df["away"]
    df["ftr"] = df["ftr"].where(df["ftr"].isin(["H", "D", "A"]))
    df["season"] = df["season"].astype(int)
    return df.reset_index(drop=True)


def load_results() -> pd.DataFrame:
    frames = []
    for path in sorted(RAW_DIR.glob("E0_*.csv")):
        code = path.stem.split("_")[1]
        start = 2000 + int(code[:2]) if int(code[:2]) < 90 else 1900 + int(code[:2])
        frames.append(normalize(_read_csv(path), start))
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["ftr"]).drop_duplicates("match_id", keep="last")
    return df.sort_values(["kickoff", "home"]).reset_index(drop=True)


def load_fixtures() -> pd.DataFrame:
    """Upcoming EPL fixtures with pre-match odds (published by football-data.co.uk each week)."""
    resp = requests.get(FIXTURES_URL, headers=HTTP_HEADERS, timeout=60)
    resp.raise_for_status()
    (RAW_DIR / "fixtures.csv").write_bytes(resp.content)
    raw = _read_csv(resp.content)
    raw = raw[raw["Div"] == "E0"]
    if raw.empty:
        return pd.DataFrame()
    df = normalize(raw, None)
    return df.sort_values("kickoff").reset_index(drop=True)
