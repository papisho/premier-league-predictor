"""Public website: upcoming predictions, live track record, backtest results and team ratings.

Reads only files committed by the pipeline (data/predictions, reports, site), so it runs on
Streamlit Community Cloud without the database or any model training.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "data" / "predictions" / "log.csv"
REPORTS = ROOT / "reports"
SITE = ROOT / "site"
NEWS = SITE / "news.json"

OUTCOME_COLORS = {"Home": "#0B1F3A", "Draw": "#8A93A3", "Away": "#C8102E"}

st.set_page_config(
    page_title="PL Predictor",
    page_icon=":soccer:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=Source+Sans+3:wght@400;500;600&display=swap');

:root {
  --navy: #0B1F3A;
  --navy-soft: #16325A;
  --offwhite: #F5F7FA;
  --ink: #1A2332;
  --muted: #5B667A;
  --accent: #C8102E;
  --line: #D7DEE8;
  --card: #FFFFFF;
}

html, body, [class*="css"] {
  font-family: "Source Sans 3", "Segoe UI", sans-serif;
  color: var(--ink);
}

.stApp {
  background:
    radial-gradient(1200px 500px at 10% -10%, rgba(200, 16, 46, 0.08), transparent 55%),
    linear-gradient(180deg, #EEF2F7 0%, var(--offwhite) 38%, #F8FAFC 100%);
}

[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1rem; }
section.main > div { padding-top: 0.5rem; }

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
  background: var(--card);
  border: 1px solid var(--line) !important;
  border-radius: 10px !important;
  box-shadow: 0 1px 0 rgba(11, 31, 58, 0.04);
  transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
  animation: fadeUp 0.45s ease-out both;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
  transform: translateY(-2px);
  border-color: #B8C4D6 !important;
  box-shadow: 0 8px 22px rgba(11, 31, 58, 0.08);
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
  border-radius: 6px;
  background: #E4EAF2;
}
.news-thumb-empty {
  width: 72px;
  height: 54px;
  border-radius: 6px;
  background: linear-gradient(135deg, #E4EAF2, #F3F6FA);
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
  color: var(--navy-soft);
  background: #E8EEF6;
  border-radius: 4px;
  padding: 0.12rem 0.4rem;
  margin-right: 0.35rem;
}

.right-rail {
  position: sticky;
  top: 1rem;
}

@keyframes fadeUp {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: translateY(0); }
}

@media (max-width: 900px) {
  .brand-name { font-size: 2.2rem; }
  .right-rail { position: static; }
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


def prob_bar(row: pd.Series, prefix: str = "p_", height: int = 70) -> go.Figure:
    values = [row[f"{prefix}h"], row[f"{prefix}d"], row[f"{prefix}a"]]
    fig = go.Figure()
    for (label, color), v in zip(OUTCOME_COLORS.items(), values):
        fig.add_trace(go.Bar(
            x=[v], y=[""], orientation="h", name=label, marker_color=color,
            text=f"{label} {v:.0%}", textposition="inside", insidetextanchor="middle",
            hovertemplate=f"{label}: {v:.1%}<extra></extra>",
        ))
    fig.update_layout(
        barmode="stack", height=height, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False, range=[0, 1]), yaxis=dict(visible=False),
        font=dict(family="Source Sans 3, sans-serif"),
    )
    return fig


def match_card(row: pd.Series, favourite: str) -> None:
    pick = {"H": row["home"], "D": "Draw", "A": row["away"]}[row["pick"]]
    star = " ★" if favourite in (row["home"], row["away"]) else ""
    with st.container(border=True):
        st.markdown(f"### {row['home']} vs {row['away']}{star}")
        st.caption(row["kickoff"].strftime("%a %d %b %Y, %H:%M UK time"))
        st.plotly_chart(
            prob_bar(row), width="stretch", config={"displayModeBar": False},
            key=f"model_{row['match_id']}",
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pick", pick)
        c2.metric(f"Likeliest score ({row['top_score_p']:.0%})", row["top_score"])
        c3.metric("Over 2.5 goals", f"{row['p_over25']:.0%}")
        c4.metric("Both teams score", f"{row['p_btts']:.0%}")
        with st.expander("More markets and the bookmaker view"):
            d1, d2, d3 = st.columns(3)
            d1.metric(f"{row['home']} or draw", f"{row['p_home_or_draw']:.0%}")
            d2.metric(f"{row['away']} or draw", f"{row['p_away_or_draw']:.0%}")
            d3.metric("Either team wins", f"{row['p_home_or_away']:.0%}")
            st.write(
                f"Expected goals: **{row['home']} {row['exp_home_goals']:.2f} - "
                f"{row['exp_away_goals']:.2f} {row['away']}**. Top scorelines: {row['top_scores']}"
            )
            if pd.notna(row.get("book_p_h")):
                st.caption("Bookmaker implied probabilities (margin removed)")
                st.plotly_chart(
                    prob_bar(row, "book_p_", 50), width="stretch",
                    config={"displayModeBar": False}, key=f"book_{row['match_id']}",
                )
            for side in ("home", "away"):
                if isinstance(row.get(f"{side}_absences"), str) and row[f"{side}_absences"]:
                    st.write(f"Key absences for {row[side]} (FPL): {row[f'{side}_absences']}")


def upcoming_frame(log: pd.DataFrame, favourite: str) -> pd.DataFrame:
    now = pd.Timestamp.now(tz="Europe/London").tz_localize(None)
    upcoming = log[log["result"].isna() & (log["kickoff"] > now)] if not log.empty else log
    if upcoming.empty:
        return upcoming
    if favourite != "(none)":
        upcoming = pd.concat([
            upcoming[(upcoming.home == favourite) | (upcoming.away == favourite)],
            upcoming[(upcoming.home != favourite) & (upcoming.away != favourite)],
        ])
    return upcoming


def page_predictions(upcoming: pd.DataFrame, favourite: str) -> None:
    if upcoming.empty:
        st.info(
            "No upcoming fixtures right now. Predictions appear once the next round's "
            "fixtures and odds are published."
        )
        return
    meta = json.loads((SITE / "predictions.json").read_text()) if (SITE / "predictions.json").exists() else {}
    st.caption(
        f"Model version {meta.get('model_version', '?')}, updated {meta.get('generated_at', '?')}. "
        "Predictions lock at kickoff and are never edited afterwards."
    )
    for _, row in upcoming.iterrows():
        match_card(row, favourite)


def matchweek_visual(upcoming: pd.DataFrame, ratings: pd.DataFrame) -> None:
    st.markdown('<p class="panel-title">MATCHWEEK</p>', unsafe_allow_html=True)
    if upcoming.empty:
        st.caption("No fixtures to chart right now.")
        return

    slice_df = upcoming.head(8).copy()
    if not ratings.empty and {"team", "strength"}.issubset(ratings.columns):
        strength = ratings.set_index("team")["strength"]
        slice_df["home_s"] = slice_df["home"].map(strength)
        slice_df["away_s"] = slice_df["away"].map(strength)
        labels = [
            f"{h} vs {a}" for h, a in zip(slice_df["home"], slice_df["away"])
        ]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="Home strength", y=labels, x=slice_df["home_s"], orientation="h",
            marker_color="#0B1F3A", hovertemplate="%{y}<br>Home: %{x:.2f}<extra></extra>",
        ))
        fig.add_trace(go.Bar(
            name="Away strength", y=labels, x=slice_df["away_s"], orientation="h",
            marker_color="#C8102E", hovertemplate="%{y}<br>Away: %{x:.2f}<extra></extra>",
        ))
        fig.update_layout(
            barmode="group", height=max(220, 46 * len(labels) + 40),
            margin=dict(l=0, r=10, t=8, b=0), legend=dict(orientation="h", y=1.12),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(title="Dixon-Coles strength", gridcolor="#E4EAF2"),
            yaxis=dict(autorange="reversed"),
            font=dict(family="Source Sans 3, sans-serif", size=12, color="#1A2332"),
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key="mw_strength")
        st.caption("Team strength from the live Dixon-Coles ratings for the next fixtures.")
    else:
        # Fallback: model home-win probability strip when ratings are missing.
        labels = [f"{r.home} vs {r.away}" for r in slice_df.itertuples()]
        fig = go.Figure(go.Bar(
            y=labels, x=slice_df["p_h"], orientation="h", marker_color="#0B1F3A",
            text=[f"{p:.0%}" for p in slice_df["p_h"]], textposition="outside",
            hovertemplate="%{y}<br>P(home): %{x:.1%}<extra></extra>",
        ))
        fig.update_layout(
            height=max(220, 46 * len(labels) + 20),
            margin=dict(l=0, r=40, t=8, b=0),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(range=[0, 1], title="P(home win)", gridcolor="#E4EAF2"),
            yaxis=dict(autorange="reversed"), showlegend=False,
            font=dict(family="Source Sans 3, sans-serif", size=12, color="#1A2332"),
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
        f'<p class="panel-note">Headlines via {source} · cached {fetched}</p>',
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


def page_track_record(log: pd.DataFrame) -> None:
    done = log[log["result"].notna()] if not log.empty else log
    if done.empty:
        st.info("No graded predictions yet. The live track record starts with the first predicted round.")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Graded matches", len(done))
    c2.metric("Model accuracy", f"{done['correct'].mean():.1%}")
    c3.metric("Model RPS", f"{done['rps'].mean():.4f}")
    c4.metric(
        "Bookmaker RPS", f"{done['book_rps'].mean():.4f}",
        f"{done['rps'].mean() - done['book_rps'].mean():+.4f} model vs book", delta_color="inverse",
    )
    curve = done.assign(model=done["rps"].expanding().mean(), bookmaker=done["book_rps"].expanding().mean())
    st.line_chart(curve.set_index("kickoff")[["model", "bookmaker"]], y_label="Cumulative RPS (lower is better)")
    show = done.assign(
        score=done["fthg"].astype("Int64").astype(str) + "-" + done["ftag"].astype("Int64").astype(str)
    )
    st.dataframe(
        show[["kickoff", "home", "away", "p_h", "p_d", "p_a", "pick", "result", "score",
              "top_score", "correct", "rps", "book_rps"]]
        .sort_values("kickoff", ascending=False),
        hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["p_h", "p_d", "p_a", "rps", "book_rps"]},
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
    teams = sorted(set(log["home"]) | set(log["away"])) if not log.empty else []
    favourite = st.sidebar.selectbox(
        "Favourite team", ["(none)", *teams],
        index=(teams.index("Arsenal") + 1) if "Arsenal" in teams else 0,
    )
    st.sidebar.markdown(
        "An ensemble of logistic regression, LightGBM and a Dixon-Coles goals model, trained on every "
        "Premier League match since 2000-01 and retrained automatically as results come in."
    )
    inject_chrome(favourite)

    upcoming = upcoming_frame(log, favourite)
    ratings = load_csv(SITE / "ratings.csv")

    tabs = st.tabs(["Upcoming", "Track record", "Progress", "Backtest", "Team ratings"])
    with tabs[0]:
        left, right = st.columns([1.4, 1], gap="large")
        with left:
            page_predictions(upcoming, favourite)
        with right:
            page_sidebar_feed(upcoming, ratings)
    with tabs[1]:
        page_track_record(log)
    with tabs[2]:
        page_progress()
    with tabs[3]:
        page_backtest()
    with tabs[4]:
        page_ratings()


main()
