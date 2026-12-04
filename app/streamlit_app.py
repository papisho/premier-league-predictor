"""Public website: upcoming predictions, live track record, backtest results and team ratings.

Reads only files committed by the pipeline (data/predictions, reports, site), so it runs on
Streamlit Community Cloud without the database or any model training.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "data" / "predictions" / "log.csv"
REPORTS = ROOT / "reports"
SITE = ROOT / "site"

OUTCOME_COLORS = {"Home": "#1f77b4", "Draw": "#9e9e9e", "Away": "#d62728"}

st.set_page_config(page_title="Premier League Predictor", page_icon=":soccer:", layout="wide")


@st.cache_data(ttl=600)
def load_log() -> pd.DataFrame:
    if not LOG.exists():
        return pd.DataFrame()
    df = pd.read_csv(LOG, parse_dates=["kickoff"])
    return df.sort_values("kickoff")


@st.cache_data(ttl=600)
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def prob_bar(row: pd.Series, prefix: str = "p_", height: int = 70) -> go.Figure:
    values = [row[f"{prefix}h"], row[f"{prefix}d"], row[f"{prefix}a"]]
    fig = go.Figure()
    for (label, color), v in zip(OUTCOME_COLORS.items(), values):
        fig.add_trace(go.Bar(
            x=[v], y=[""], orientation="h", name=label, marker_color=color,
            text=f"{label} {v:.0%}", textposition="inside", insidetextanchor="middle",
            hovertemplate=f"{label}: {v:.1%}<extra></extra>",
        ))
    fig.update_layout(barmode="stack", height=height, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      xaxis=dict(visible=False, range=[0, 1]), yaxis=dict(visible=False))
    return fig


def match_card(row: pd.Series, favourite: str) -> None:
    pick = {"H": row["home"], "D": "Draw", "A": row["away"]}[row["pick"]]
    star = " :star:" if favourite in (row["home"], row["away"]) else ""
    with st.container(border=True):
        st.markdown(f"### {row['home']} vs {row['away']}{star}")
        st.caption(row["kickoff"].strftime("%a %d %b %Y, %H:%M UK time"))
        st.plotly_chart(prob_bar(row), width="stretch", config={"displayModeBar": False},
                        key=f"model_{row['match_id']}")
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
            st.write(f"Expected goals: **{row['home']} {row['exp_home_goals']:.2f} - "
                     f"{row['exp_away_goals']:.2f} {row['away']}**. Top scorelines: {row['top_scores']}")
            if pd.notna(row.get("book_p_h")):
                st.caption("Bookmaker implied probabilities (margin removed)")
                st.plotly_chart(prob_bar(row, "book_p_", 50), width="stretch",
                                config={"displayModeBar": False}, key=f"book_{row['match_id']}")
            for side in ("home", "away"):
                if isinstance(row.get(f"{side}_absences"), str) and row[f"{side}_absences"]:
                    st.write(f"Key absences for {row[side]} (FPL): {row[f'{side}_absences']}")


def page_predictions(log: pd.DataFrame, favourite: str) -> None:
    now = pd.Timestamp.now(tz="Europe/London").tz_localize(None)
    upcoming = log[log["result"].isna() & (log["kickoff"] > now)] if not log.empty else log
    if upcoming.empty:
        st.info("No upcoming fixtures right now. Predictions appear once the next round's fixtures and odds are published.")
        return
    meta = json.loads((SITE / "predictions.json").read_text()) if (SITE / "predictions.json").exists() else {}
    st.caption(f"Model version {meta.get('model_version', '?')}, updated {meta.get('generated_at', '?')}. "
               "Predictions lock at kickoff and are never edited afterwards.")
    if favourite != "(none)":
        upcoming = pd.concat([upcoming[(upcoming.home == favourite) | (upcoming.away == favourite)],
                              upcoming[(upcoming.home != favourite) & (upcoming.away != favourite)]])
    cols = st.columns(2)
    for i, (_, row) in enumerate(upcoming.iterrows()):
        with cols[i % 2]:
            match_card(row, favourite)


def page_track_record(log: pd.DataFrame) -> None:
    done = log[log["result"].notna()] if not log.empty else log
    if done.empty:
        st.info("No graded predictions yet. The live track record starts with the first predicted round.")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Graded matches", len(done))
    c2.metric("Model accuracy", f"{done['correct'].mean():.1%}")
    c3.metric("Model RPS", f"{done['rps'].mean():.4f}")
    c4.metric("Bookmaker RPS", f"{done['book_rps'].mean():.4f}",
              f"{done['rps'].mean() - done['book_rps'].mean():+.4f} model vs book", delta_color="inverse")
    curve = done.assign(model=done["rps"].expanding().mean(), bookmaker=done["book_rps"].expanding().mean())
    st.line_chart(curve.set_index("kickoff")[["model", "bookmaker"]], y_label="Cumulative RPS (lower is better)")
    show = done.assign(score=done["fthg"].astype("Int64").astype(str) + "-" + done["ftag"].astype("Int64").astype(str))
    st.dataframe(
        show[["kickoff", "home", "away", "p_h", "p_d", "p_a", "pick", "result", "score", "top_score", "correct", "rps", "book_rps"]]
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
    st.dataframe(summary, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ["rps", "log_loss", "brier", "accuracy"]})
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
    st.markdown("How the model improved during development (walk-forward RPS, lower is better), "
                "and every retraining run since it went live.")
    ms = load_csv(REPORTS / "milestones.csv")
    if not ms.empty:
        st.image(str(REPORTS / "figures" / "progress_milestones.png"))
        st.dataframe(ms, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ["rps", "accuracy", "gap_to_bookmaker"]})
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
    st.markdown("Dixon-Coles **attack** (above 0 means scores more than average) and **defence** "
                "(below 0 means concedes less), plus each team's current Elo rating.")
    st.dataframe(ratings, hide_index=True, width="stretch", height=35 * (len(ratings) + 1) + 3,
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["attack", "defence", "strength"]}
                 | {"elo": st.column_config.NumberColumn(format="%.0f")})


def main() -> None:
    st.title("Premier League Predictor")
    log = load_log()
    teams = sorted(set(log["home"]) | set(log["away"])) if not log.empty else []
    favourite = st.sidebar.selectbox("Favourite team", ["(none)", *teams],
                                     index=(teams.index("Arsenal") + 1) if "Arsenal" in teams else 0)
    st.sidebar.markdown(
        "An ensemble of logistic regression, LightGBM and a Dixon-Coles goals model, trained on every "
        "Premier League match since 2000-01 and retrained automatically as results come in."
    )
    tabs = st.tabs(["Upcoming", "Track record", "Progress", "Backtest", "Team ratings"])
    with tabs[0]:
        page_predictions(log, favourite)
    with tabs[1]:
        page_track_record(log)
    with tabs[2]:
        page_progress()
    with tabs[3]:
        page_backtest()
    with tabs[4]:
        page_ratings()


main()
