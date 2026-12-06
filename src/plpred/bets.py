"""Pick Best, Risk, and Smart bets from the markets stored on a prediction row.

Best = highest probability among candidates.
Risk = highest remaining candidate with p >= 0.5 from a different market family.
Smart = 1X2 outcome where model probability most exceeds the bookmaker (value edge),
        plus a one-line xG / absences blurb.
"""
from __future__ import annotations

from typing import Any, Mapping, NamedTuple


class Bet(NamedTuple):
    label: str
    probability: float
    family: str


class SmartBet(NamedTuple):
    label: str
    side: str
    edge: float
    model_p: float
    book_p: float
    blurb: str


# Minimum model-minus-book gap (probability points) to show a Smart chip.
SMART_EDGE_MIN = 0.03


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


def _smart_blurb(row: Mapping[str, Any]) -> str:
    parts: list[str] = []
    eh, ea = _f(row, "exp_home_goals"), _f(row, "exp_away_goals")
    if eh is not None and ea is not None:
        parts.append(f"xG {eh:.1f}-{ea:.1f}")
    home = str(row.get("home") or "Home")
    away = str(row.get("away") or "Away")
    for side, team in (("home", home), ("away", away)):
        absences = row.get(f"{side}_absences")
        if isinstance(absences, str) and absences.strip():
            names = [n.strip() for n in absences.split(",") if n.strip()]
            short = ", ".join(names[:2])
            if len(names) > 2:
                short += f" +{len(names) - 2}"
            parts.append(f"{team} out: {short}")
    return " · ".join(parts)


def select_smart(row: Mapping[str, Any], *, min_edge: float = SMART_EDGE_MIN) -> SmartBet | None:
    """Largest model-vs-book 1X2 edge, or None when books are missing / edge is tiny."""
    home = str(row.get("home") or "Home")
    away = str(row.get("away") or "Away")
    options = [
        ("H", f"{home} win", _f(row, "p_h"), _f(row, "book_p_h")),
        ("D", "Draw", _f(row, "p_d"), _f(row, "book_p_d")),
        ("A", f"{away} win", _f(row, "p_a"), _f(row, "book_p_a")),
    ]
    scored: list[SmartBet] = []
    blurb = _smart_blurb(row)
    for side, label, model_p, book_p in options:
        if model_p is None or book_p is None:
            continue
        edge = model_p - book_p
        if edge < min_edge:
            continue
        scored.append(SmartBet(
            label=label,
            side=side,
            edge=edge,
            model_p=model_p,
            book_p=book_p,
            blurb=blurb,
        ))
    if not scored:
        return None
    return max(scored, key=lambda s: s.edge)
