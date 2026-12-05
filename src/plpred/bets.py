"""Pick a Best bet and a Risk bet from the markets stored on a prediction row.

Best = highest probability among candidates.
Risk = highest remaining candidate with p >= 0.5 from a different market family.
"""
from __future__ import annotations

from typing import Any, Mapping, NamedTuple


class Bet(NamedTuple):
    label: str
    probability: float
    family: str


def _f(row: Mapping[str, Any], key: str) -> float | None:
    val = row.get(key)
    if val is None:
        return None
    try:
        if val != val:  # NaN
            return None
        return float(val)
    except (TypeError, ValueError):
        return None


def candidate_bets(row: Mapping[str, Any]) -> list[Bet]:
    home = str(row.get("home") or "Home")
    away = str(row.get("away") or "Away")
    candidates: list[Bet] = []

    def add(label: str, p: float | None, family: str) -> None:
        if p is None:
            return
        candidates.append(Bet(label=label, probability=float(p), family=family))

    add(f"{home} win", _f(row, "p_h"), "home_dc")
    add("Draw", _f(row, "p_d"), "draw")
    add(f"{away} win", _f(row, "p_a"), "away_dc")
    add(f"{home} or draw", _f(row, "p_home_or_draw"), "home_dc")
    add(f"{away} or draw", _f(row, "p_away_or_draw"), "away_dc")

    over25 = _f(row, "p_over25")
    under25 = _f(row, "p_under25")
    if under25 is None and over25 is not None:
        under25 = 1.0 - over25
    add("Over 2.5 goals", over25, "goals")
    add("Under 2.5 goals", under25, "goals")

    under15 = _f(row, "p_under15")
    add("Under 1.5 goals", under15, "goals")

    btts = _f(row, "p_btts")
    add("Both teams score", btts, "btts")
    if btts is not None:
        add("BTTS no", 1.0 - btts, "btts")

    top = row.get("top_score")
    top_p = _f(row, "top_score_p")
    if top and top_p is not None:
        add(f"Correct score {top}", top_p, "score")

    return candidates


def select_bets(row: Mapping[str, Any]) -> tuple[Bet | None, Bet | None]:
    """Return (best, risk). Risk may be None when no other market clears 0.5."""
    cands = candidate_bets(row)
    if not cands:
        return None, None
    best = max(cands, key=lambda b: b.probability)
    risk_pool = [b for b in cands if b.family != best.family and b.probability >= 0.5]
    risk = max(risk_pool, key=lambda b: b.probability) if risk_pool else None
    return best, risk
