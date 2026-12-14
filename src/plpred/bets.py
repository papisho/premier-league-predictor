"""Pick Best, Risk, Smart, Goals, and BTTS bets from a prediction row.

Best = highest probability among candidates.
Risk = highest remaining candidate with p >= 0.5 from a different market family.
Smart = 1X2 outcome where model probability most exceeds the bookmaker (value edge).
Goals = highest-probability Over/Under among 1.5 / 2.5 / 3.5.
BTTS = Yes if p_btts >= 0.5 else No.
"""
from __future__ import annotations

import re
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

_GOALS_LINE_RE = re.compile(r"^(Over|Under)\s+(\d+\.5)\s+goals$", re.I)
_CORRECT_SCORE_RE = re.compile(r"^Correct score\s+(\d+)-(\d+)$", re.I)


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


def _derive_ou(row: Mapping[str, Any], over_key: str, under_key: str) -> tuple[float | None, float | None]:
    over = _f(row, over_key)
    under = _f(row, under_key)
    if under is None and over is not None:
        under = 1.0 - over
    if over is None and under is not None:
        over = 1.0 - under
    return over, under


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

    for line, over_key, under_key in (
        ("1.5", "p_over15", "p_under15"),
        ("2.5", "p_over25", "p_under25"),
        ("3.5", "p_over35", "p_under35"),
    ):
        over, under = _derive_ou(row, over_key, under_key)
        add(f"Over {line} goals", over, "goals")
        add(f"Under {line} goals", under, "goals")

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


def select_goals_pick(row: Mapping[str, Any]) -> Bet | None:
    """Highest-probability Over/Under among available 1.5 / 2.5 / 3.5 lines."""
    pool: list[Bet] = []
    for line, over_key, under_key in (
        ("1.5", "p_over15", "p_under15"),
        ("2.5", "p_over25", "p_under25"),
        ("3.5", "p_over35", "p_under35"),
    ):
        over, under = _derive_ou(row, over_key, under_key)
        if over is not None:
            pool.append(Bet(f"Over {line} goals", over, "goals"))
        if under is not None:
            pool.append(Bet(f"Under {line} goals", under, "goals"))
    if not pool:
        return None
    return max(pool, key=lambda b: b.probability)


def select_btts_pick(row: Mapping[str, Any]) -> Bet | None:
    btts = _f(row, "p_btts")
    if btts is None:
        return None
    if btts >= 0.5:
        return Bet("BTTS yes", btts, "btts")
    return Bet("BTTS no", 1.0 - btts, "btts")


def settle_smart_side(side: str, result: str) -> bool | None:
    """Settle a frozen Smart 1X2 side (H/D/A) against the full-time result."""
    s = str(side).strip().upper()
    r = str(result).strip().upper()
    if s not in {"H", "D", "A"} or r not in {"H", "D", "A"}:
        return None
    return s == r


def freeze_market_picks(row: Mapping[str, Any]) -> dict[str, Any]:
    """Columns to persist on the prediction log at predict time.

    Smart is only frozen when book odds exist and model edge clears SMART_EDGE_MIN;
    otherwise smart_* stay null and Track record skips the fixture for Smart.
    """
    best, _risk = select_bets(row)
    goals = select_goals_pick(row)
    btts = select_btts_pick(row)
    smart = select_smart(row)
    out = {
        "best_label": best.label if best else None,
        "best_p": best.probability if best else None,
        "goals_pick": goals.label if goals else None,
        "goals_p": goals.probability if goals else None,
        "btts_pick": btts.label if btts else None,
        "btts_p": btts.probability if btts else None,
        "smart_label": None,
        "smart_side": None,
        "smart_edge": None,
        "smart_model_p": None,
        "smart_book_p": None,
    }
    if smart is not None:
        out.update({
            "smart_label": smart.label,
            "smart_side": smart.side,
            "smart_edge": smart.edge,
            "smart_model_p": smart.model_p,
            "smart_book_p": smart.book_p,
        })
    return out


def settle_goals_label(label: str, total_goals: float) -> bool | None:
    m = _GOALS_LINE_RE.match(label.strip())
    if not m:
        return None
    side, line = m.group(1).lower(), float(m.group(2))
    # Line 2.5 → over means total > 2
    threshold = line - 0.5
    if side == "over":
        return total_goals > threshold
    return total_goals <= threshold


def settle_btts_label(label: str, fthg: float, ftag: float) -> bool | None:
    both = fthg > 0 and ftag > 0
    text = label.strip().lower()
    if text in {"both teams score", "btts yes"}:
        return both
    if text in {"btts no"}:
        return not both
    return None


def settle_best_label(
    label: str,
    *,
    home: str,
    away: str,
    result: str,
    fthg: float,
    ftag: float,
) -> bool | None:
    """Settle a frozen Best-bet label. Returns None if the label is unrecognised."""
    text = label.strip()
    low = text.lower()
    total = float(fthg) + float(ftag)

    goals = settle_goals_label(text, total)
    if goals is not None:
        return goals
    btts = settle_btts_label(text, float(fthg), float(ftag))
    if btts is not None:
        return btts

    cs = _CORRECT_SCORE_RE.match(text)
    if cs:
        return int(fthg) == int(cs.group(1)) and int(ftag) == int(cs.group(2))

    if low == "draw":
        return result == "D"
    if text == f"{home} win":
        return result == "H"
    if text == f"{away} win":
        return result == "A"
    if text == f"{home} or draw":
        return result in {"H", "D"}
    if text == f"{away} or draw":
        return result in {"A", "D"}
    if low in {"either team wins", f"{home} or {away}".lower()}:
        return result in {"H", "A"}
    return None


def smart_empty_reason(row: Mapping[str, Any], *, min_edge: float = SMART_EDGE_MIN) -> str:
    """Copy for an empty Smart chip."""
    books = [_f(row, k) for k in ("book_p_h", "book_p_d", "book_p_a")]
    if any(b is None for b in books):
        return "No book odds yet"
    return f"No clear edge vs market (±{min_edge * 100:.0f}pp)"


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
