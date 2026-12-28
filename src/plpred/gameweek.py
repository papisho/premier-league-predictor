"""Premier League gameweek helpers (FPL event / fixture numbering).

Used by ingest (attach GW), pipeline (open-GW predict gate), and publish (site/gameweeks.json).
"""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)


def _fpl_dates(fpl_fx: pd.DataFrame) -> pd.DataFrame:
    out = fpl_fx.copy()
    if "date" not in out.columns:
        kick = pd.to_datetime(out["kickoff_utc"], utc=True, errors="coerce")
        out["date"] = kick.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
    else:
        out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    return out


def attach_gameweek(
    fixtures: pd.DataFrame,
    fpl_fx: pd.DataFrame | None = None,
    org: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Left-join FPL gameweek (then org matchday) onto fixture rows."""
    out = fixtures.copy()
    if out.empty:
        out["gameweek"] = pd.Series(dtype="Int64")
        return out
    if "gameweek" not in out.columns:
        out["gameweek"] = pd.NA
    out["gameweek"] = pd.to_numeric(out["gameweek"], errors="coerce").astype("Int64")

    if "date" not in out.columns and "kickoff" in out.columns:
        out["date"] = pd.to_datetime(out["kickoff"], errors="coerce").dt.normalize()
    elif "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()

    if fpl_fx is not None and not fpl_fx.empty and {"home", "away", "gameweek"}.issubset(fpl_fx.columns):
        fpl = _fpl_dates(fpl_fx)
        keyed = fpl.dropna(subset=["gameweek"]).drop_duplicates(["home", "away", "date"], keep="last")
        out = out.merge(
            keyed[["home", "away", "date", "gameweek"]].rename(columns={"gameweek": "gw_fpl"}),
            on=["home", "away", "date"], how="left",
        )
        out["gameweek"] = out["gameweek"].fillna(out["gw_fpl"])
        out = out.drop(columns=["gw_fpl"])
        still = out["gameweek"].isna()
        if still.any():
            pair = (
                fpl.dropna(subset=["gameweek"])
                .sort_values("date")
                .drop_duplicates(["home", "away"], keep="last")
            )
            out = out.merge(
                pair[["home", "away", "gameweek"]].rename(columns={"gameweek": "gw_pair"}),
                on=["home", "away"], how="left",
            )
            out["gameweek"] = out["gameweek"].fillna(out["gw_pair"])
            out = out.drop(columns=["gw_pair"])

    if org is not None and not org.empty and "matchday" in org.columns:
        still = out["gameweek"].isna()
        if still.any():
            md = org.dropna(subset=["matchday"]).drop_duplicates(["home", "away"], keep="last")
            out = out.merge(
                md[["home", "away", "matchday"]].rename(columns={"matchday": "gw_org"}),
                on=["home", "away"], how="left",
            )
            out["gameweek"] = out["gameweek"].fillna(pd.to_numeric(out["gw_org"], errors="coerce"))
            out = out.drop(columns=["gw_org"])

    out["gameweek"] = pd.to_numeric(out["gameweek"], errors="coerce").astype("Int64")
    return out


def backfill_log_gameweeks(logged: pd.DataFrame, fpl_fx: pd.DataFrame) -> pd.DataFrame:
    """Assign gameweek on existing log rows via FPL join (no re-prediction)."""
    if logged.empty:
        if "gameweek" not in logged.columns:
            logged = logged.copy()
            logged["gameweek"] = pd.Series(dtype="Int64")
        return logged
    out = logged.copy()
    if "gameweek" not in out.columns:
        out["gameweek"] = pd.NA
    need = out["gameweek"].isna() | (out["gameweek"].astype(str) == "nan")
    if not need.any() or fpl_fx is None or fpl_fx.empty:
        out["gameweek"] = pd.to_numeric(out["gameweek"], errors="coerce").astype("Int64")
        return out
    tmp = out.loc[need, ["home", "away", "kickoff"]].copy()
    tmp["date"] = pd.to_datetime(tmp["kickoff"], errors="coerce").dt.normalize()
    attached = attach_gameweek(tmp, fpl_fx)
    out.loc[need, "gameweek"] = attached["gameweek"].to_numpy()
    out["gameweek"] = pd.to_numeric(out["gameweek"], errors="coerce").astype("Int64")
    return out


def gameweek_complete(
    gw: int,
    fpl_fx: pd.DataFrame,
    logged: pd.DataFrame,
) -> bool:
    """True when every FPL fixture in ``gw`` is FT and any logged rows are graded.

    FPL often leaves ``finished=False`` until bonus points post; ``finished_provisional``
    means the match is over for grading purposes.
    """
    if fpl_fx is None or fpl_fx.empty or "gameweek" not in fpl_fx.columns:
        return False
    slate = fpl_fx[fpl_fx["gameweek"] == gw]
    if slate.empty:
        return False
    if "finished_provisional" in slate.columns:
        prov = slate["finished_provisional"].fillna(False).astype(bool)
    else:
        prov = pd.Series(False, index=slate.index)
    if "finished" in slate.columns:
        fin = slate["finished"].fillna(False).astype(bool)
    else:
        fin = pd.Series(False, index=slate.index)
    done_flags = prov | fin
    if not bool(done_flags.all()):
        return False
    if logged is None or logged.empty or "gameweek" not in logged.columns:
        return True
    in_log = logged[logged["gameweek"] == gw]
    if in_log.empty:
        return True
    return bool(in_log["result"].notna().all())


def resolve_open_gameweek(
    events: pd.DataFrame,
    fpl_fx: pd.DataFrame,
    logged: pd.DataFrame,
) -> int | None:
    """Prefer FPL is_current; if that GW is complete, use is_next. Else earliest unfinished."""
    if events is not None and not events.empty and "gameweek" in events.columns:
        is_cur = events["is_current"] if "is_current" in events.columns else False
        is_nxt = events["is_next"] if "is_next" in events.columns else False
        current = events.loc[is_cur == True, "gameweek"]  # noqa: E712
        nxt = events.loc[is_nxt == True, "gameweek"]  # noqa: E712
        if len(current):
            gw = int(current.iloc[0])
            if gameweek_complete(gw, fpl_fx, logged):
                if len(nxt):
                    return int(nxt.iloc[0])
                return gw + 1 if gw < 38 else None
            return gw
        if len(nxt):
            return int(nxt.iloc[0])

    if fpl_fx is not None and not fpl_fx.empty and "gameweek" in fpl_fx.columns:
        unfinished = fpl_fx
        if "finished" in fpl_fx.columns:
            unfinished = fpl_fx[~fpl_fx["finished"].astype(bool)]
        if not unfinished.empty:
            return int(unfinished["gameweek"].min())
        return int(fpl_fx["gameweek"].max()) if fpl_fx["gameweek"].notna().any() else None
    return None


def _match_payload(row: pd.Series, include_preds: bool) -> dict[str, Any]:
    base = {
        "match_id": row.get("match_id"),
        "kickoff": pd.Timestamp(row["kickoff"]).isoformat() if pd.notna(row.get("kickoff")) else None,
        "home": row.get("home"),
        "away": row.get("away"),
        "gameweek": int(row["gameweek"]) if pd.notna(row.get("gameweek")) else None,
    }
    if not include_preds:
        return base
    for col in (
        "p_h", "p_d", "p_a", "pick", "top_score", "top_score_p", "p_over25", "p_btts",
        "p_home_or_draw", "p_away_or_draw", "p_home_or_away",
        "p_over15", "p_under15", "p_under25", "p_over35", "p_under35",
        "exp_home_goals", "exp_away_goals", "top_scores",
        "best_label", "best_p", "goals_pick", "goals_p", "btts_pick", "btts_p",
        "smart_label", "smart_side", "smart_edge", "smart_model_p", "smart_book_p",
        "risk_label", "risk_side", "risk_p", "risk_return", "risk_model",
        "book_p_h", "book_p_d", "book_p_a",
        "home_absences", "away_absences",
        "result", "fthg", "ftag", "correct", "rps", "book_rps", "book_correct",
        "best_correct", "goals_correct", "btts_correct", "smart_correct", "risk_correct",
        "model_version", "predicted_at",
    ):
        if col in row.index and pd.notna(row.get(col)):
            val = row[col]
            if hasattr(val, "item"):
                try:
                    val = val.item()
                except (ValueError, AttributeError):
                    pass
            base[col] = val
    return base


def build_gameweeks_payload(
    *,
    season: int,
    open_gw: int | None,
    predicted_gw: int | None,
    events: pd.DataFrame,
    fpl_fx: pd.DataFrame,
    logged: pd.DataFrame,
    generated_at: str,
) -> dict[str, Any]:
    """Site JSON: every GW with status past/current/future and match lists."""
    gws: list[int] = []
    if events is not None and not events.empty:
        gws = sorted(int(x) for x in events["gameweek"].dropna().unique())
    elif fpl_fx is not None and not fpl_fx.empty:
        gws = sorted(int(x) for x in fpl_fx["gameweek"].dropna().unique())
    else:
        gws = list(range(1, 39))

    names = {}
    if events is not None and not events.empty and "name" in events.columns:
        names = {int(r.gameweek): r.name for r in events.itertuples() if pd.notna(r.gameweek)}

    log_by_gw = {}
    if logged is not None and not logged.empty and "gameweek" in logged.columns:
        for gw, grp in logged.groupby(logged["gameweek"].dropna().astype(int)):
            log_by_gw[int(gw)] = grp

    fpl_by_gw = {}
    if fpl_fx is not None and not fpl_fx.empty:
        fpl_dated = _fpl_dates(fpl_fx)
        for gw, grp in fpl_dated.groupby(fpl_dated["gameweek"].dropna().astype(int)):
            fpl_by_gw[int(gw)] = grp

    blocks = []
    for gw in gws:
        if open_gw is None:
            status = "future"
        elif gw < open_gw:
            status = "past"
        elif gw == open_gw:
            status = "current"
        else:
            status = "future"

        matches: list[dict[str, Any]] = []
        if status in ("past", "current") and gw in log_by_gw:
            for _, row in log_by_gw[gw].sort_values("kickoff").iterrows():
                matches.append(_match_payload(row, include_preds=True))
        elif status == "future" and gw in fpl_by_gw:
            for _, row in fpl_by_gw[gw].sort_values("date").iterrows():
                kick = row.get("kickoff_utc")
                if pd.notna(kick):
                    kick = pd.Timestamp(kick).tz_convert("Europe/London").tz_localize(None)
                matches.append({
                    "match_id": None,
                    "kickoff": kick.isoformat() if kick is not None and pd.notna(kick) else None,
                    "home": row["home"],
                    "away": row["away"],
                    "gameweek": gw,
                })
        elif status == "current" and gw in fpl_by_gw and not matches:
            # Open GW not yet predicted: still list fixtures for the UI notice.
            for _, row in fpl_by_gw[gw].sort_values("date").iterrows():
                kick = row.get("kickoff_utc")
                if pd.notna(kick):
                    kick = pd.Timestamp(kick).tz_convert("Europe/London").tz_localize(None)
                matches.append({
                    "match_id": None,
                    "kickoff": kick.isoformat() if kick is not None and pd.notna(kick) else None,
                    "home": row["home"],
                    "away": row["away"],
                    "gameweek": gw,
                })

        blocks.append({
            "gameweek": gw,
            "name": names.get(gw, f"Gameweek {gw}"),
            "status": status,
            "matches": matches,
        })

    return {
        "generated_at": generated_at,
        "season": int(season),
        "open_gameweek": open_gw,
        "predicted_gameweek": predicted_gw,
        "gameweeks": blocks,
    }
