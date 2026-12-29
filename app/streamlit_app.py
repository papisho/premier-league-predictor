"""Public website: upcoming predictions, live track record, backtest results and team ratings.

Reads only files committed by the pipeline (data/predictions, reports, site), so it runs on
Streamlit Community Cloud without the database or any model training.
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
_SRC = ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from plpred.bets import (  # noqa: E402
    Bet,
    RiskBet,
    SmartBet,
    frozen_risk,
    risk_empty_reason,
    select_best,
    select_risk,
    select_btts_pick,
    select_goals_pick,
    select_smart,
    smart_empty_reason,
)
from plpred.chat import (  # noqa: E402
    PROVIDERS,
    build_model_context,
    chat_completion,
    format_web_reply,
    search_web,
    wants_external,
)
LOG = ROOT / "data" / "predictions" / "log.csv"
REPORTS = ROOT / "reports"
SITE = ROOT / "site"
NEWS = SITE / "news.json"
GAMEWEEKS = SITE / "gameweeks.json"

st.set_page_config(
    page_title="PL Predictor",
    page_icon=":soccer:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=Source+Sans+3:wght@400;500;600&display=swap');

:root, [data-theme="light"] {
  --navy: #0B1F3A;
  --navy-soft: #16325A;
  --offwhite: #F5F7FA;
  --ink: #1A2332;
  --muted: #5B667A;
  --accent: #C8102E;
  --line: #D7DEE8;
  --card: #FFFFFF;
  --card-hover-border: #B8C4D6;
  --shadow: 0 1px 0 rgba(11, 31, 58, 0.04);
  --shadow-hover: 0 10px 28px rgba(11, 31, 58, 0.10);
  --bg0: #EEF2F7;
  --bg1: #F8FAFC;
  --accent-glow: rgba(200, 16, 46, 0.08);
  --thumb-bg: #E4EAF2;
  --thumb-empty: linear-gradient(135deg, #E4EAF2, #F3F6FA);
  --badge-bg: #E8EEF6;
  --badge-ink: #16325A;
  --strip-home: #0B1F3A;
  --strip-draw: #8A93A3;
  --strip-away: #C8102E;
  --strip-label: #FFFFFF;
  --bet-best-bg: #E8F1FF;
  --bet-best-border: #9BB6DE;
  --bet-risk-bg: #FDECEE;
  --bet-risk-border: #E8A0A8;
  --bet-smart-bg: #E8F6EF;
  --bet-smart-border: #8EBEA4;
  --chart-ink: #1A2332;
  --chart-grid: #E4EAF2;
}

[data-theme="dark"] {
  --navy: #E8EEF6;
  --navy-soft: #C5D0E0;
  --offwhite: #0F1724;
  --ink: #E8EEF6;
  --muted: #A7B3C7;
  --accent: #FF4D6A;
  --line: #2A3A52;
  --card: #152238;
  --card-hover-border: #3D5273;
  --shadow: 0 1px 0 rgba(0, 0, 0, 0.25);
  --shadow-hover: 0 12px 28px rgba(0, 0, 0, 0.35);
  --bg0: #0B1220;
  --bg1: #101A2B;
  --accent-glow: rgba(255, 77, 106, 0.12);
  --thumb-bg: #1E2E46;
  --thumb-empty: linear-gradient(135deg, #1E2E46, #243652);
  --badge-bg: #1E2E46;
  --badge-ink: #C5D0E0;
  --strip-home: #5B8DEF;
  --strip-draw: #8A93A3;
  --strip-away: #FF4D6A;
  --strip-label: #FFFFFF;
  --bet-best-bg: #1A2F4D;
  --bet-best-border: #3D5F8F;
  --bet-risk-bg: #3A1F2A;
  --bet-risk-border: #8F3D4D;
  --bet-smart-bg: #1A3A2E;
  --bet-smart-border: #3D8F6A;
  --chart-ink: #E8EEF6;
  --chart-grid: #2A3A52;
}

html, body, [class*="css"] {
  font-family: "Source Sans 3", "Segoe UI", sans-serif;
  color: var(--ink);
}

.stApp {
  background:
    radial-gradient(1200px 500px at 10% -10%, var(--accent-glow), transparent 55%),
    linear-gradient(180deg, var(--bg0) 0%, var(--offwhite) 38%, var(--bg1) 100%);
  color: var(--ink);
}

[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1rem; }
section.main > div { padding-top: 0.5rem; }

/* Streamlit markdown / captions inherit readable ink */
.stMarkdown, .stMarkdown p, .stCaption, [data-testid="stCaptionContainer"] {
  color: var(--ink);
}
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
  color: var(--ink) !important;
}

.brand-wrap {
  animation: fadeUp 0.55s ease-out both;
  margin: 0.25rem 0 1.25rem 0;
  padding-bottom: 0.85rem;
  border-bottom: 1px solid var(--line);
}
.brand-name {
  font-family: "Barlow Condensed", "Arial Narrow", sans-serif;
  font-weight: 700;
  font-size: clamp(2.4rem, 4vw, 3.2rem);
  letter-spacing: 0.02em;
  line-height: 0.95;
  color: var(--navy);
  margin: 0;
}
.brand-name span { color: var(--accent); }
.brand-sub {
  margin: 0.45rem 0 0 0;
  color: var(--muted);
  font-size: 1.02rem;
  max-width: 38rem;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--card) !important;
  border: 1px solid var(--line) !important;
  border-radius: 18px !important;
  box-shadow: var(--shadow);
  transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
  animation: fadeUp 0.45s ease-out both;
  overflow: hidden;
}
@media (hover: hover) {
  div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    transform: translateY(-2px);
    border-color: var(--card-hover-border) !important;
    box-shadow: var(--shadow-hover);
  }
}

.panel-title {
  font-family: "Barlow Condensed", "Arial Narrow", sans-serif;
  font-weight: 700;
  font-size: 1.45rem;
  letter-spacing: 0.03em;
  color: var(--navy);
  margin: 0 0 0.35rem 0;
}
.panel-note {
  color: var(--muted);
  font-size: 0.9rem;
  margin: 0 0 0.85rem 0;
}

.match-header {
  margin: 0.15rem 0 0.55rem 0;
}
.match-title {
  font-family: "Barlow Condensed", "Arial Narrow", sans-serif;
  font-weight: 700;
  font-size: clamp(1.45rem, 2.4vw, 1.85rem);
  letter-spacing: 0.02em;
  color: var(--navy);
  margin: 0;
  line-height: 1.05;
}
.match-kickoff {
  color: var(--muted);
  font-size: 0.88rem;
  margin: 0.28rem 0 0 0;
}

.prob-strip {
  display: flex;
  width: 100%;
  height: 44px;
  border-radius: 999px;
  overflow: hidden;
  margin: 0.35rem 0 0.85rem 0;
  box-shadow: inset 0 0 0 1px rgba(0,0,0,0.06);
}
.prob-seg {
  display: flex;
  align-items: center;
  justify-content: center;
  min-width: 0;
  color: var(--strip-label);
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.01em;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  padding: 0 0.35rem;
}
.prob-seg.home { background: var(--strip-home); }
.prob-seg.draw { background: var(--strip-draw); }
.prob-seg.away { background: var(--strip-away); }
.prob-seg.tiny { font-size: 0; padding: 0; }

.bet-stack { display: flex; flex-direction: column; gap: 0.55rem; }
.bet-chip {
  border-radius: 14px;
  border: 1px solid var(--line);
  padding: 0.65rem 0.75rem;
  background: var(--card);
}
.bet-chip.best {
  background: var(--bet-best-bg);
  border-color: var(--bet-best-border);
}
.bet-chip.risk {
  background: var(--bet-risk-bg);
  border-color: var(--bet-risk-border);
}
.bet-chip.smart {
  background: var(--bet-smart-bg);
  border-color: var(--bet-smart-border);
}
.bet-blurb {
  margin: 0.25rem 0 0 0;
  color: var(--muted);
  font-size: 0.72rem;
  line-height: 1.3;
}
.bet-kicker {
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--muted);
  margin: 0 0 0.2rem 0;
}
.bet-label {
  font-weight: 600;
  color: var(--navy);
  margin: 0;
  line-height: 1.25;
  font-size: 0.95rem;
}
.bet-prob {
  margin: 0.2rem 0 0 0;
  color: var(--ink);
  font-family: "Barlow Condensed", "Arial Narrow", sans-serif;
  font-weight: 700;
  font-size: 1.35rem;
  letter-spacing: 0.02em;
}
.bet-empty {
  color: var(--muted);
  font-size: 0.82rem;
  margin: 0;
}

.news-item {
  display: grid;
  grid-template-columns: 72px 1fr;
  gap: 0.75rem;
  padding: 0.75rem 0;
  border-bottom: 1px solid var(--line);
  animation: fadeUp 0.5s ease-out both;
}
.news-item:last-child { border-bottom: none; }
.news-thumb {
  width: 72px;
  height: 54px;
  object-fit: cover;
  border-radius: 8px;
  background: var(--thumb-bg);
}
.news-thumb-empty {
  width: 72px;
  height: 54px;
  border-radius: 8px;
  background: var(--thumb-empty);
}
.news-title a {
  color: var(--navy);
  text-decoration: none;
  font-weight: 600;
  line-height: 1.25;
}
.news-title a:hover { color: var(--accent); }
.news-meta {
  color: var(--muted);
  font-size: 0.78rem;
  margin-top: 0.25rem;
}
.source-badge {
  display: inline-block;
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--badge-ink);
  background: var(--badge-bg);
  border-radius: 4px;
  padding: 0.12rem 0.4rem;
  margin-right: 0.35rem;
}

.right-rail { position: sticky; top: 1rem; }

@keyframes fadeUp {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: translateY(0); }
}

@media (max-width: 900px) {
  .brand-name { font-size: 2.2rem; }
  .right-rail { position: static; }
  .prob-strip { height: 40px; }
  .bet-prob { font-size: 1.2rem; }
}
</style>
"""


@st.cache_data(ttl=600)
def load_log() -> pd.DataFrame:
    if not LOG.exists():
        return pd.DataFrame()
    df = pd.read_csv(LOG, parse_dates=["kickoff"])
    return df.sort_values("kickoff")


@st.cache_data(ttl=600)
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(ttl=600)
def load_news() -> dict:
    if not NEWS.exists():
        return {}
    try:
        return json.loads(NEWS.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


@st.cache_data(ttl=600)
def load_gameweeks() -> dict:
    if not GAMEWEEKS.exists():
        return {}
    try:
        return json.loads(GAMEWEEKS.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _theme_base() -> str:
    """Resolved Streamlit theme: 'light' or 'dark' (system is already resolved)."""
    try:
        theme = st.context.theme
        base = getattr(theme, "type", None) or getattr(theme, "base", None)
        if base in ("light", "dark"):
            return base
    except Exception:
        pass
    try:
        base = st.get_option("theme.base")
        if base in ("light", "dark"):
            return base
    except Exception:
        pass
    return "light"


def inject_chrome(favourite: str) -> None:
    st.markdown(APP_CSS, unsafe_allow_html=True)
    fav_note = (
        f" Favourite team pinned: <strong>{html.escape(favourite)}</strong>."
        if favourite != "(none)" else ""
    )
    st.markdown(
        f"""
        <div class="brand-wrap">
          <p class="brand-name">PL <span>Predictor</span></p>
          <p class="brand-sub">Premier League win / draw / loss forecasts, locked before kickoff
          and graded against the bookmakers.{fav_note}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def prob_strip_html(row: pd.Series, prefix: str = "p_") -> str:
    parts = [
        ("home", "Home", float(row[f"{prefix}h"])),
        ("draw", "Draw", float(row[f"{prefix}d"])),
        ("away", "Away", float(row[f"{prefix}a"])),
    ]
    segs = []
    for cls, label, p in parts:
        pct = max(0.0, min(100.0, p * 100))
        tiny = " tiny" if pct < 8 else ""
        text = "" if pct < 8 else html.escape(f"{label} {p:.0%}")
        title = html.escape(f"{label}: {p:.1%}")
        segs.append(
            f'<div class="prob-seg {cls}{tiny}" style="flex:{p:.6f}" title="{title}">{text}</div>'
        )
    return f'<div class="prob-strip">{"".join(segs)}</div>'


def bet_chip_html(kind: str, bet: Bet | RiskBet | None, *, row: pd.Series | None = None) -> str:
    if bet is None:
        if kind == "risk":
            reason = risk_empty_reason(row) if row is not None else "No upset in range"
            return (
                '<div class="bet-chip risk">'
                '<p class="bet-kicker">Risk bet</p>'
                f'<p class="bet-empty">{html.escape(reason)}</p>'
                "</div>"
            )
        return ""
    kicker = "Best bet" if kind == "best" else "Risk bet"
    if isinstance(bet, RiskBet):
        prob_line = f"{bet.probability:.0%} · ~{bet.fair_return:.1f}x return"
    else:
        prob_line = f"{bet.probability:.0%}"
    return (
        f'<div class="bet-chip {kind}">'
        f'<p class="bet-kicker">{kicker}</p>'
        f'<p class="bet-label">{html.escape(bet.label)}</p>'
        f'<p class="bet-prob">{html.escape(prob_line)}</p>'
        "</div>"
    )


def smart_chip_html(smart: SmartBet | None, row: pd.Series | None = None) -> str:
    if smart is None:
        # Do not use `row or {}` — Series truthiness is ambiguous and raises ValueError.
        reason = (
            smart_empty_reason(row)
            if row is not None
            else "No clear edge vs market (±3pp)"
        )
        return (
            '<div class="bet-chip smart">'
            '<p class="bet-kicker">Smart bet</p>'
            f'<p class="bet-empty">{html.escape(reason)}</p>'
            "</div>"
        )
    edge_pp = f"+{smart.edge * 100:.0f}pp vs book"
    blurb = (
        f'<p class="bet-blurb">{html.escape(smart.blurb)}</p>'
        if smart.blurb else ""
    )
    return (
        f'<div class="bet-chip smart">'
        f'<p class="bet-kicker">Smart bet</p>'
        f'<p class="bet-label">{html.escape(smart.label)}</p>'
        f'<p class="bet-prob">{html.escape(edge_pp)}</p>'
        f"{blurb}"
        "</div>"
    )


def _frozen_or_select_goals(row: pd.Series) -> Bet | None:
    if pd.notna(row.get("goals_pick")) and pd.notna(row.get("goals_p")):
        return Bet(str(row["goals_pick"]), float(row["goals_p"]), "goals")
    return select_goals_pick(row)


def _frozen_or_select_btts(row: pd.Series) -> Bet | None:
    if pd.notna(row.get("btts_pick")) and pd.notna(row.get("btts_p")):
        return Bet(str(row["btts_pick"]), float(row["btts_p"]), "btts")
    return select_btts_pick(row)


def _frozen_or_select_best(row: pd.Series) -> Bet | None:
    if pd.notna(row.get("best_label")) and pd.notna(row.get("best_p")):
        return Bet(str(row["best_label"]), float(row["best_p"]), "best")
    return select_best(row)


def _verdict_caption(flag) -> str | None:
    if pd.isna(flag):
        return None
    return "Right" if int(flag) == 1 else "Wrong"


def _short_goals_label(label: str) -> str:
    """'Over 2.5 goals' -> 'Over 2.5' for compact metrics."""
    text = label.strip()
    if text.lower().endswith(" goals"):
        return text[: -len(" goals")]
    return text


def _short_btts_label(label: str) -> str:
    """'BTTS yes' / 'Both teams score' -> 'Yes'."""
    low = label.strip().lower()
    if low in {"btts yes", "both teams score"}:
        return "Yes"
    if low in {"btts no"}:
        return "No"
    return label


def _pin_favourite(df: pd.DataFrame, favourite: str) -> pd.DataFrame:
    if df.empty or favourite == "(none)":
        return df
    return pd.concat([
        df[(df.home == favourite) | (df.away == favourite)],
        df[(df.home != favourite) & (df.away != favourite)],
    ])


def _fmt_kickoff(value) -> str:
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        return "Kickoff TBC"
    return ts.strftime("%a %d %b %Y, %H:%M UK time")


def match_card(row: pd.Series, favourite: str, *, graded: bool = False) -> None:
    has_pick = pd.notna(row.get("pick")) and str(row.get("pick")) in {"H", "D", "A"}
    pick = {"H": row["home"], "D": "Draw", "A": row["away"]}[row["pick"]] if has_pick else "—"
    star = " ★" if favourite in (row["home"], row["away"]) else ""
    kickoff = _fmt_kickoff(row["kickoff"])
    best = _frozen_or_select_best(row) if has_pick and pd.notna(row.get("p_h")) else None
    if has_pick and pd.notna(row.get("risk_model")):
        risk = frozen_risk(row)
    elif has_pick and not graded and pd.notna(row.get("p_h")):
        # Open fixtures predicted before Risk was frozen still get a rule-based chip.
        risk = select_risk(row)
    else:
        risk = None
    smart = select_smart(row) if has_pick and pd.notna(row.get("p_h")) else None
    goals = _frozen_or_select_goals(row) if has_pick else None
    btts = _frozen_or_select_btts(row) if has_pick else None

    result_banner = ""
    if graded and pd.notna(row.get("result")):
        score = ""
        if pd.notna(row.get("fthg")) and pd.notna(row.get("ftag")):
            score = f" · {int(row['fthg'])}-{int(row['ftag'])}"
        correct = row.get("correct")
        if pd.notna(correct):
            verdict = "Correct" if int(correct) == 1 else "Wrong"
            tone = "#1B7F4E" if int(correct) == 1 else "#C8102E"
        else:
            verdict = "Graded"
            tone = "var(--muted)"
        result_banner = (
            f'<p class="match-kickoff" style="color:{tone};font-weight:600;">'
            f"{html.escape(verdict)}{html.escape(score)} · result {html.escape(str(row['result']))}</p>"
        )

    strip = prob_strip_html(row) if pd.notna(row.get("p_h")) else ""

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="match-header">
              <p class="match-title">{html.escape(f"{row['home']} vs {row['away']}{star}")}</p>
              <p class="match-kickoff">{html.escape(kickoff)}</p>
              {result_banner}
            </div>
            {strip}
            """,
            unsafe_allow_html=True,
        )

        if pd.notna(row.get("p_h")):
            metrics_col, bets_col = st.columns([3, 1.15], gap="medium")
            with metrics_col:
                c1, c2 = st.columns(2)
                c1.metric("Pick (H/D/A)", pick)
                caption = _verdict_caption(row.get("correct")) if graded else None
                if caption:
                    c1.caption(caption)
                c2.metric(f"Likeliest score ({row['top_score_p']:.0%})", row["top_score"])

                g1, g2 = st.columns(2)
                if goals is not None:
                    g1.metric(
                        "Goals pick",
                        f"{_short_goals_label(goals.label)} · {goals.probability:.0%}",
                    )
                    if graded:
                        gcap = _verdict_caption(row.get("goals_correct"))
                        if gcap:
                            g1.caption(gcap)
                else:
                    g1.metric("Goals pick", "—")
                if pd.notna(row.get("p_over25")):
                    g2.metric("Over 2.5 goals", f"{row['p_over25']:.0%}")

                b1, b2 = st.columns(2)
                if btts is not None:
                    b1.metric(
                        "BTTS pick",
                        f"{_short_btts_label(btts.label)} · {btts.probability:.0%}",
                    )
                    if graded:
                        bcap = _verdict_caption(row.get("btts_correct"))
                        if bcap:
                            b1.caption(bcap)
                else:
                    b1.metric("BTTS pick", "—")
                if pd.notna(row.get("p_btts")):
                    b2.metric("Both teams score", f"{row['p_btts']:.0%}")
            with bets_col:
                if not graded:
                    chips = (
                        f'{bet_chip_html("best", best)}'
                        f'{bet_chip_html("risk", risk, row=row)}'
                        f"{smart_chip_html(smart, row)}"
                    )
                    st.markdown(f'<div class="bet-stack">{chips}</div>', unsafe_allow_html=True)
                else:
                    if pd.notna(row.get("rps")):
                        st.metric("RPS", f"{float(row['rps']):.3f}")
                    if best is not None:
                        st.caption(f"Best: {best.label} ({best.probability:.0%})")
                        bcap = _verdict_caption(row.get("best_correct"))
                        if bcap:
                            st.caption(bcap)
                    if risk is not None or pd.notna(row.get("risk_label")):
                        rl = risk.label if risk is not None else str(row.get("risk_label"))
                        rp = risk.probability if risk is not None else row.get("risk_p")
                        st.caption(f"Risk: {rl} ({float(rp):.0%})" if pd.notna(rp) else f"Risk: {rl}")
                        rcap = _verdict_caption(row.get("risk_correct"))
                        if rcap:
                            st.caption(f"Risk {rcap}")
                    if smart is not None or pd.notna(row.get("smart_label")):
                        sl = smart.label if smart is not None else str(row.get("smart_label"))
                        st.caption(f"Smart: {sl}")
                        scap = _verdict_caption(row.get("smart_correct"))
                        if scap:
                            st.caption(f"Smart {scap}")

            with st.expander("More markets and the bookmaker view"):
                d1, d2, d3 = st.columns(3)
                d1.metric(f"{row['home']} or draw", f"{row['p_home_or_draw']:.0%}")
                d2.metric(f"{row['away']} or draw", f"{row['p_away_or_draw']:.0%}")
                d3.metric("Either team wins", f"{row['p_home_or_away']:.0%}")
                if pd.notna(row.get("exp_home_goals")):
                    st.write(
                        f"Expected goals: **{row['home']} {row['exp_home_goals']:.2f} - "
                        f"{row['exp_away_goals']:.2f} {row['away']}**. Top scorelines: {row.get('top_scores', '')}"
                    )
                if pd.notna(row.get("book_p_h")):
                    st.caption("Bookmaker implied probabilities (margin removed)")
                    st.markdown(prob_strip_html(row, "book_p_"), unsafe_allow_html=True)
                for side in ("home", "away"):
                    if isinstance(row.get(f"{side}_absences"), str) and row[f"{side}_absences"]:
                        st.write(f"Key absences for {row[side]} (FPL): {row[f'{side}_absences']}")


def fixture_card(row: dict | pd.Series, favourite: str) -> None:
    home = row["home"] if isinstance(row, dict) else row["home"]
    away = row["away"] if isinstance(row, dict) else row["away"]
    kick = row.get("kickoff") if isinstance(row, dict) else row.get("kickoff")
    star = " ★" if favourite in (home, away) else ""
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="match-header">
              <p class="match-title">{html.escape(f"{home} vs {away}{star}")}</p>
              <p class="match-kickoff">{html.escape(_fmt_kickoff(kick))}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Fixtures only — probabilities unlock after the previous gameweek ends.")


def gw_matches_frame(log: pd.DataFrame, gameweek: int) -> pd.DataFrame:
    if log.empty or "gameweek" not in log.columns:
        return log.head(0)
    out = log[log["gameweek"] == gameweek].copy()
    out["kickoff"] = pd.to_datetime(out["kickoff"], errors="coerce")
    return out.sort_values("kickoff")


def remaining_frame(log: pd.DataFrame, gameweek: int, favourite: str) -> pd.DataFrame:
    """Ungraded matches in this GW — stay visible through kickoff until the result is graded."""
    gw = gw_matches_frame(log, gameweek)
    rem = gw[gw["result"].isna()] if not gw.empty else gw
    return _pin_favourite(rem, favourite)


def page_gameweek(
    *,
    log: pd.DataFrame,
    favourite: str,
    selected_gw: int,
    open_gw: int | None,
    gw_meta: dict,
) -> pd.DataFrame:
    """Render past / current / future GW. Returns the match frame used for the right-rail chart."""
    blocks = {int(b["gameweek"]): b for b in gw_meta.get("gameweeks", []) if b.get("gameweek") is not None}
    block = blocks.get(selected_gw, {})
    status = block.get("status")
    if status is None and open_gw is not None:
        status = "past" if selected_gw < open_gw else ("current" if selected_gw == open_gw else "future")
    elif status is None:
        status = "future"

    meta = json.loads((SITE / "predictions.json").read_text()) if (SITE / "predictions.json").exists() else {}
    st.caption(
        f"Gameweek {selected_gw} · model {meta.get('model_version', '?')} · "
        f"updated {meta.get('generated_at', gw_meta.get('generated_at', '?'))}. "
        "Predictions lock at kickoff and are never edited afterwards."
    )

    if status == "future":
        prior = (open_gw if open_gw is not None else selected_gw - 1)
        st.info(f"Predictions available after Gameweek {prior} ends.")
        fixtures = block.get("matches") or []
        if favourite != "(none)":
            fixtures = sorted(
                fixtures,
                key=lambda m: 0 if favourite in (m.get("home"), m.get("away")) else 1,
            )
        if not fixtures:
            st.caption("No fixtures listed for this gameweek yet.")
            return pd.DataFrame()
        for m in fixtures:
            fixture_card(m, favourite)
        return pd.DataFrame(fixtures)

    if status == "past":
        rows = gw_matches_frame(log, selected_gw)
        if rows.empty and block.get("matches"):
            rows = pd.DataFrame(block["matches"])
            if "kickoff" in rows.columns:
                rows["kickoff"] = pd.to_datetime(rows["kickoff"], errors="coerce")
        rows = _pin_favourite(rows, favourite)
        if rows.empty:
            st.info("No locked predictions for this gameweek.")
            return rows
        done = rows["result"].notna().sum() if "result" in rows.columns else 0
        right = int(rows["correct"].fillna(0).sum()) if "correct" in rows.columns else 0
        st.markdown(f"**{int(done)}** graded · **{right}** correct picks")
        for _, row in rows.iterrows():
            match_card(row, favourite, graded=True)
        return rows

    # current — keep cards until graded (including in-play after kickoff)
    remaining = remaining_frame(log, selected_gw, favourite)
    if remaining.empty and (log.empty or "gameweek" not in log.columns or log["gameweek"].isna().all()):
        st.warning(
            "Gameweek tags are missing on the prediction log, so this week cannot be listed yet. "
            "They refresh with the next pipeline publish."
        )
        return remaining
    if remaining.empty:
        played = _pin_favourite(gw_matches_frame(log, selected_gw), favourite)
        if open_gw is not None and selected_gw == open_gw and not played.empty and played["result"].notna().all():
            st.info(
                f"All Gameweek {selected_gw} matches are graded. "
                "Predictions for the next gameweek appear after the pipeline unlocks it."
            )
            for _, row in played.iterrows():
                match_card(row, favourite, graded=True)
            return played
        st.info("No remaining fixtures with predictions for this gameweek.")
        return remaining

    st.markdown(f"**{len(remaining)}** remaining this gameweek")
    for _, row in remaining.iterrows():
        match_card(row, favourite, graded=False)
    return remaining


def _chart_layout(**kwargs):
    base = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans 3, sans-serif", size=12, color="var(--chart-ink)"),
    )
    # Plotly cannot use CSS vars; pick from resolved theme.
    ink = "#E8EEF6" if _theme_base() == "dark" else "#1A2332"
    grid = "#2A3A52" if _theme_base() == "dark" else "#E4EAF2"
    base["font"] = dict(family="Source Sans 3, sans-serif", size=12, color=ink)
    base.update(kwargs)
    return base, grid, ink


def matchweek_visual(upcoming: pd.DataFrame, ratings: pd.DataFrame) -> None:
    st.markdown('<p class="panel-title">MATCHWEEK</p>', unsafe_allow_html=True)
    if upcoming.empty:
        st.caption("No fixtures to chart right now.")
        return

    slice_df = upcoming.head(8).copy()
    layout_base, grid, _ink = _chart_layout()
    home_color = "#5B8DEF" if _theme_base() == "dark" else "#0B1F3A"
    away_color = "#FF4D6A" if _theme_base() == "dark" else "#C8102E"

    if not ratings.empty and {"team", "strength"}.issubset(ratings.columns):
        strength = ratings.set_index("team")["strength"]
        slice_df["home_s"] = slice_df["home"].map(strength)
        slice_df["away_s"] = slice_df["away"].map(strength)
        labels = [f"{h} vs {a}" for h, a in zip(slice_df["home"], slice_df["away"])]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="Home strength", y=labels, x=slice_df["home_s"], orientation="h",
            marker_color=home_color, hovertemplate="%{y}<br>Home: %{x:.2f}<extra></extra>",
        ))
        fig.add_trace(go.Bar(
            name="Away strength", y=labels, x=slice_df["away_s"], orientation="h",
            marker_color=away_color, hovertemplate="%{y}<br>Away: %{x:.2f}<extra></extra>",
        ))
        fig.update_layout(
            **layout_base,
            barmode="group", height=max(220, 46 * len(labels) + 40),
            margin=dict(l=0, r=10, t=8, b=0), legend=dict(orientation="h", y=1.12),
            xaxis=dict(title="Dixon-Coles strength", gridcolor=grid),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key="mw_strength")
        st.caption("Team strength from the live Dixon-Coles ratings for the next fixtures.")
    else:
        labels = [f"{r.home} vs {r.away}" for r in slice_df.itertuples()]
        fig = go.Figure(go.Bar(
            y=labels, x=slice_df["p_h"], orientation="h", marker_color=home_color,
            text=[f"{p:.0%}" for p in slice_df["p_h"]], textposition="outside",
            hovertemplate="%{y}<br>P(home): %{x:.1%}<extra></extra>",
        ))
        fig.update_layout(
            **layout_base,
            height=max(220, 46 * len(labels) + 20),
            margin=dict(l=0, r=40, t=8, b=0),
            xaxis=dict(range=[0, 1], title="P(home win)", gridcolor=grid),
            yaxis=dict(autorange="reversed"), showlegend=False,
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key="mw_ph")


def _source_label(source: str) -> str:
    return {
        "premierleague.com": "Premier League",
        "bbc_sport_rss": "BBC Sport",
        "none": "—",
    }.get(source, source or "—")


def page_sidebar_feed(upcoming: pd.DataFrame, ratings: pd.DataFrame) -> None:
    st.markdown('<div class="right-rail">', unsafe_allow_html=True)
    with st.container(border=True):
        matchweek_visual(upcoming, ratings)

    st.markdown(
        '<p class="panel-title" style="margin-top:1rem;">LEAGUE NEWS</p>',
        unsafe_allow_html=True,
    )
    news = load_news()
    items = news.get("items") or []
    if not items:
        st.info("News refreshes with the daily update. Check back after the next pipeline run.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    fetched = news.get("fetched_at", "?")
    source = _source_label(str(news.get("source", "")))
    st.markdown(
        f'<p class="panel-note">Headlines via {html.escape(source)} · cached {html.escape(str(fetched))}</p>',
        unsafe_allow_html=True,
    )
    badge = html.escape(_source_label(str(news.get("source", ""))))
    for item in items:
        title = html.escape(item.get("title") or "")
        link = html.escape(item.get("link") or "#", quote=True)
        summary = html.escape(item.get("summary") or "")
        image = item.get("image")
        published = html.escape((item.get("published") or "").replace("T", " ").replace("Z", " UTC"))
        thumb = (
            f'<img class="news-thumb" src="{html.escape(str(image), quote=True)}" alt="" loading="lazy" />'
            if image else '<div class="news-thumb-empty"></div>'
        )
        meta_bits = [f'<span class="source-badge">{badge}</span>']
        if published:
            meta_bits.append(published)
        st.markdown(
            f"""
            <div class="news-item">
              {thumb}
              <div>
                <div class="news-title"><a href="{link}" target="_blank" rel="noopener noreferrer">{title}</a></div>
                <div class="news-meta">{"".join(meta_bits)}</div>
                <div class="news-meta">{summary}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def _track_gw_groups(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """Newest gameweek first. Rows without a GW go last under 'No GW'."""
    if df.empty:
        return []
    work = df.copy()
    if "gameweek" not in work.columns:
        return [("No GW", work.sort_values("kickoff", ascending=False))]
    work["_gw_sort"] = pd.to_numeric(work["gameweek"], errors="coerce")
    groups: list[tuple[str, pd.DataFrame]] = []
    known = work[work["_gw_sort"].notna()]
    for gw in sorted(known["_gw_sort"].unique(), reverse=True):
        chunk = known[known["_gw_sort"] == gw].drop(columns="_gw_sort").sort_values("kickoff", ascending=False)
        groups.append((f"GW{int(gw)}", chunk))
    unknown = work[work["_gw_sort"].isna()].drop(columns="_gw_sort", errors="ignore")
    if not unknown.empty:
        groups.append(("No GW", unknown.sort_values("kickoff", ascending=False)))
    return groups


def page_track_record(log: pd.DataFrame) -> None:
    done = log[log["result"].notna()] if not log.empty else log
    if done.empty:
        st.info("No graded predictions yet. The live track record starts with the first predicted round.")
        return

    market = st.radio(
        "Market",
        ["1X2", "Best bet", "Risk bet", "BTTS", "Goals", "Smart bet"],
        horizontal=True,
        help="1X2 RPS is the serious metric (draw probability is graded even when Pick is H or A). "
             "Risk is a 20–45% draw or underdog pick locked at predict time. "
             "Smart only counts fixtures locked with book odds and ≥3pp model edge. "
             "Expand a gameweek for the match table.",
    )
    show = done.assign(
        score=done["fthg"].astype("Int64").astype(str) + "-" + done["ftag"].astype("Int64").astype(str)
    )

    if market == "1X2":
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Graded matches", len(done))
        c2.metric("Pick accuracy", f"{done['correct'].mean():.1%}")
        c3.metric("Model RPS", f"{done['rps'].mean():.4f}")
        c4.metric(
            "Bookmaker RPS", f"{done['book_rps'].mean():.4f}",
            f"{done['rps'].mean() - done['book_rps'].mean():+.4f} model vs book", delta_color="inverse",
        )
        with st.expander("Cumulative RPS chart", expanded=False):
            curve = done.assign(
                model=done["rps"].expanding().mean(),
                bookmaker=done["book_rps"].expanding().mean(),
            )
            st.line_chart(
                curve.set_index("kickoff")[["model", "bookmaker"]],
                y_label="Cumulative RPS (lower is better)",
            )
        cols = ["kickoff", "home", "away", "p_h", "p_d", "p_a", "pick", "result", "score",
                "top_score", "correct", "rps", "book_rps"]
        col_cfg = {
            c: st.column_config.NumberColumn(format="%.2f")
            for c in ["p_h", "p_d", "p_a", "rps", "book_rps"]
        }
        for i, (label, chunk) in enumerate(_track_gw_groups(show)):
            n = len(chunk)
            hits = int(chunk["correct"].fillna(0).sum()) if "correct" in chunk.columns else 0
            rps_mean = float(chunk["rps"].mean()) if "rps" in chunk.columns and chunk["rps"].notna().any() else float("nan")
            title = f"{label} · {n} matches · {hits}/{n} picks"
            if rps_mean == rps_mean:
                title += f" · RPS {rps_mean:.3f}"
            with st.expander(title, expanded=(i == 0)):
                st.dataframe(
                    chunk[[c for c in cols if c in chunk.columns]],
                    hide_index=True, width="stretch",
                    column_config=col_cfg,
                )
        return

    pick_col, p_col, correct_col = {
        "Best bet": ("best_label", "best_p", "best_correct"),
        "Risk bet": ("risk_label", "risk_p", "risk_correct"),
        "BTTS": ("btts_pick", "btts_p", "btts_correct"),
        "Goals": ("goals_pick", "goals_p", "goals_correct"),
        "Smart bet": ("smart_label", "smart_model_p", "smart_correct"),
    }[market]
    if correct_col not in done.columns or done[correct_col].notna().sum() == 0:
        if market == "Risk bet":
            st.info(
                "No graded Risk bets yet. Risk locks at predict time when a draw or underdog "
                "is priced at 20–45% (and at least matches the book when odds exist)."
            )
        elif market == "Smart bet":
            st.info(
                "No graded Smart bets yet. Smart locks only when book odds exist and "
                "model edge is ≥3pp at predict time; fixtures without Smart are skipped."
            )
        else:
            st.info(
                f"No graded {market} picks yet. They appear after the pipeline backfills "
                "frozen picks and settles finished matches."
            )
        return
    sub = show.dropna(subset=[correct_col])
    c1, c2, c3 = st.columns(3)
    c1.metric("Graded", len(sub))
    c2.metric("Hit rate", f"{sub[correct_col].astype(float).mean():.1%}")
    if p_col in sub.columns and sub[p_col].notna().any():
        c3.metric("Mean quoted p", f"{sub[p_col].astype(float).mean():.0%}")
    cols = ["kickoff", "home", "away", "score", pick_col, p_col, correct_col]
    if market == "Risk bet" and "risk_return" in sub.columns:
        cols.insert(-1, "risk_return")
    if market == "Smart bet" and "smart_edge" in sub.columns:
        cols.insert(-1, "smart_edge")
    cols = [c for c in cols if c in sub.columns]
    col_cfg = {
        c: st.column_config.NumberColumn(format="%.2f")
        for c in (p_col, "smart_edge") if c in cols
    }
    col_cfg[correct_col] = st.column_config.NumberColumn(format="%d")
    for i, (label, chunk) in enumerate(_track_gw_groups(sub)):
        n = len(chunk)
        hits = int(chunk[correct_col].astype(float).sum())
        title = f"{label} · {n} graded · {hits}/{n} hits ({hits / n:.0%})"
        with st.expander(title, expanded=(i == 0)):
            st.dataframe(
                chunk[cols],
                hide_index=True, width="stretch",
                column_config=col_cfg,
            )


def page_backtest() -> None:
    summary = load_csv(REPORTS / "backtest_summary.csv")
    if summary.empty:
        st.info("Run `plpred backtest` to generate results.")
        return
    st.markdown(
        "Walk-forward backtest from 2019-20 to date: each season is predicted by models trained only on "
        "earlier seasons. **RPS** (Ranked Probability Score) is the standard metric for football forecasts; "
        "lower is better. The bookmaker line is the benchmark to beat."
    )
    st.dataframe(
        summary, hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ["rps", "log_loss", "brier", "accuracy"]},
    )
    by = load_csv(REPORTS / "backtest_by_season.csv")
    if not by.empty:
        keep = by[by["model"].isin(["ensemble", "bookmaker", "elo_only", "dixon_coles"])]
        st.line_chart(keep.pivot(index="season", columns="model", values="rps"), y_label="RPS by season")
    figs = REPORTS / "figures"
    c1, c2 = st.columns(2)
    for col, name, caption in [(c1, "calibration.png", "Calibration"), (c2, "feature_importance.png", "Feature importance")]:
        if (figs / name).exists():
            col.image(str(figs / name), caption=caption)


def page_progress() -> None:
    st.markdown(
        "How the model improved during development (walk-forward RPS, lower is better), "
        "and every retraining run since it went live."
    )
    ms = load_csv(REPORTS / "milestones.csv")
    if not ms.empty:
        st.image(str(REPORTS / "figures" / "progress_milestones.png"))
        st.dataframe(
            ms, hide_index=True, width="stretch",
            column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ["rps", "accuracy", "gap_to_bookmaker"]},
        )
    live = REPORTS / "figures" / "live_track_record.png"
    if live.exists():
        st.image(str(live))
    hist = load_csv(REPORTS / "model_history.csv")
    if not hist.empty:
        st.subheader("Model versions")
        st.dataframe(hist.iloc[::-1], hide_index=True, width="stretch")
    bt = load_csv(REPORTS / "backtest_history.csv")
    if not bt.empty:
        st.subheader("Full backtest runs")
        st.dataframe(bt.iloc[::-1], hide_index=True, width="stretch")


def page_ask_ai(log: pd.DataFrame) -> None:
    st.markdown(
        "Ask about this project's frozen predictions and track record. "
        "**Default:** answers use only the model log. "
        "Check **Allow external / web** (or say **use external**) to search the live web through your provider."
    )
    with st.expander("API key & provider (BYOK)", expanded=True):
        provider = st.selectbox("Provider", list(PROVIDERS), key="ask_ai_provider")
        api_key = st.text_input(
            "Your API key",
            type="password",
            key="ask_ai_key",
            help="Stored only in this browser session on the Streamlit server. Never written to the repo.",
        )
        allow_external = st.checkbox(
            "Allow external / web for this session",
            value=False,
            key="ask_ai_external_toggle",
            help="Uses your provider's web search. Also turns on when a message contains “use external”.",
        )
        st.caption(
            "Your key is sent from this app to the chosen provider for each reply. "
            "Clear the field or close the tab when finished."
        )

    if "ask_ai_messages" not in st.session_state:
        st.session_state.ask_ai_messages = []

    for msg in st.session_state.ask_ai_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask about picks, hit rates, or best bets…")
    if not prompt:
        return

    st.session_state.ask_ai_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    external = wants_external(prompt, toggle=allow_external)
    model_ctx = build_model_context(log)

    with st.chat_message("assistant"):
        if external:
            st.caption("Mode: External")
        else:
            st.caption("Mode: Model only")
        try:
            if external:
                text, sources = search_web(
                    provider,
                    api_key,
                    prompt,
                    st.session_state.ask_ai_messages,
                    model_context=model_ctx,
                )
                reply = format_web_reply(text, sources)
            else:
                reply = chat_completion(
                    provider,
                    api_key,
                    st.session_state.ask_ai_messages,
                    model_context=model_ctx,
                )
        except ValueError as exc:
            reply = f"Could not get a reply: {exc}"
        except Exception as exc:  # noqa: BLE001
            reply = f"Unexpected error: {type(exc).__name__}: {exc}"
        st.markdown(reply)
    st.session_state.ask_ai_messages.append({"role": "assistant", "content": reply})


def page_ratings() -> None:
    ratings = load_csv(SITE / "ratings.csv")
    if ratings.empty:
        st.info("No ratings published yet.")
        return
    st.markdown(
        "Dixon-Coles **attack** (above 0 means scores more than average) and **defence** "
        "(below 0 means concedes less), plus each team's current Elo rating."
    )
    st.dataframe(
        ratings, hide_index=True, width="stretch", height=35 * (len(ratings) + 1) + 3,
        column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["attack", "defence", "strength"]}
        | {"elo": st.column_config.NumberColumn(format="%.0f")},
    )


def main() -> None:
    log = load_log()
    gw_meta = load_gameweeks()
    teams = sorted(set(log["home"]) | set(log["away"])) if not log.empty else []
    favourite = st.sidebar.selectbox(
        "Favourite team", ["(none)", *teams],
        index=(teams.index("Arsenal") + 1) if "Arsenal" in teams else 0,
    )

    open_gw = gw_meta.get("open_gameweek")
    gw_blocks = gw_meta.get("gameweeks") or []
    gw_ids = [int(b["gameweek"]) for b in gw_blocks if b.get("gameweek") is not None]
    if not gw_ids:
        if not log.empty and "gameweek" in log.columns and log["gameweek"].notna().any():
            gw_ids = sorted(int(x) for x in log["gameweek"].dropna().unique())
        else:
            gw_ids = list(range(1, 39))
    default_gw = int(open_gw) if open_gw is not None else gw_ids[0]
    if default_gw not in gw_ids:
        gw_ids = sorted(set(gw_ids) | {default_gw})
    selected_gw = st.sidebar.selectbox(
        "Game week",
        gw_ids,
        index=gw_ids.index(default_gw),
        format_func=lambda g: f"GW {g}",
    )

    st.sidebar.markdown(
        "Predictions cover one gameweek at a time. After that week is graded, the model "
        "unlocks the next slate. An ensemble of logistic regression, LightGBM and Dixon-Coles, "
        "trained since 2000-01."
    )
    inject_chrome(favourite)

    ratings = load_csv(SITE / "ratings.csv")

    tabs = st.tabs(["Upcoming", "Track record", "Ask AI", "Progress", "Backtest", "Team ratings"])
    with tabs[0]:
        left, right = st.columns([1.4, 1], gap="large")
        with left:
            shown = page_gameweek(
                log=log,
                favourite=favourite,
                selected_gw=int(selected_gw),
                open_gw=int(open_gw) if open_gw is not None else None,
                gw_meta=gw_meta,
            )
        with right:
            chart_df = shown if isinstance(shown, pd.DataFrame) else pd.DataFrame()
            if not chart_df.empty and "p_h" not in chart_df.columns:
                chart_df = remaining_frame(log, int(selected_gw), favourite)
            page_sidebar_feed(chart_df if "p_h" in chart_df.columns else remaining_frame(log, int(open_gw or selected_gw), favourite), ratings)
    with tabs[1]:
        page_track_record(log)
    with tabs[2]:
        page_ask_ai(log)
    with tabs[3]:
        page_progress()
    with tabs[4]:
        page_backtest()
    with tabs[5]:
        page_ratings()


main()
