"""Public progress reporting: how the model improved during development and since going live.

Everything here is written to reports/ (public). The trained model and its full registry
live in the private model store (models_store/), so only summaries are published.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from plpred.config import ROOT

REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
README = ROOT / "README.md"
BACKTEST_HISTORY = REPORTS_DIR / "backtest_history.csv"
MODEL_HISTORY = REPORTS_DIR / "model_history.csv"

# The development path, in the order each idea was added. Scores come from the latest
# walk-forward backtest, so this table always reflects the current data.
MILESTONES = [
    ("v0", "base_rate", "Historical base rates", "Always predict the long-run H/D/A frequencies"),
    ("v1", "elo_only", "Elo ratings", "Own Elo with margin of victory, season regression, promoted-team priors"),
    ("v2", "logistic_no_odds", "+ rolling form", "Logistic regression on Elo + 5/10-game form, shots, rest days"),
    ("v3", "logistic", "+ market odds", "Bookmaker implied probabilities as features"),
    ("v4", "dixon_coles", "Dixon-Coles (standalone)", "Scoreline grid: unlocks correct score, O/U, BTTS"),
    ("v5", "ensemble", "Ensemble", "Logistic + LightGBM + Dixon-Coles, weights from earlier seasons only"),
]


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def milestones(summary: pd.DataFrame) -> pd.DataFrame:
    s = summary.set_index("model")
    book = s.loc["bookmaker", "rps"] if "bookmaker" in s.index else float("nan")
    rows = [
        {"version": v, "milestone": name, "change": change, "rps": s.loc[key, "rps"],
         "accuracy": s.loc[key, "accuracy"], "gap_to_bookmaker": s.loc[key, "rps"] - book}
        for v, key, name, change in MILESTONES if key in s.index
    ]
    return pd.DataFrame(rows)


def append_backtest_history(summary: pd.DataFrame) -> None:
    s = summary.set_index("model")
    row = {
        "run_at": _now(), "n_matches": int(s.loc["ensemble", "n"]),
        "ensemble_rps": s.loc["ensemble", "rps"], "bookmaker_rps": s.loc["bookmaker", "rps"],
        "gap": s.loc["ensemble", "rps"] - s.loc["bookmaker", "rps"],
        "ensemble_accuracy": s.loc["ensemble", "accuracy"],
    }
    hist = pd.read_csv(BACKTEST_HISTORY) if BACKTEST_HISTORY.exists() else pd.DataFrame()
    pd.concat([hist, pd.DataFrame([row])], ignore_index=True).to_csv(BACKTEST_HISTORY, index=False, float_format="%.5f")


def write_model_history(registry: list[dict]) -> pd.DataFrame:
    cols = ["version", "trained_at", "n_train", "last_match", "gate_holdout_rps", "gate_live_rps", "promoted", "reason"]
    df = pd.DataFrame(registry).reindex(columns=cols)
    REPORTS_DIR.mkdir(exist_ok=True)
    df.to_csv(MODEL_HISTORY, index=False)
    return df


def plot_milestones(ms: pd.DataFrame, book_rps: float) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    labels = ms["version"] + "\n" + ms["milestone"]
    ax.step(labels, ms["rps"].cummin(), where="mid", lw=2, label="best model so far")
    ax.plot(labels, ms["rps"], "o", ms=7, color="tab:blue", label="each milestone")
    ax.axhline(book_rps, color="crimson", ls="--", label=f"bookmakers ({book_rps:.4f})")
    for x, y in enumerate(ms["rps"]):
        ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_ylabel("walk-forward RPS (lower is better)")
    ax.set_title("Model improvement during development")
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(FIG_DIR / "progress_milestones.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_live(log: pd.DataFrame) -> bool:
    done = log[log["result"].notna()].sort_values("kickoff")
    if len(done) < 5:
        return False
    fig, ax = plt.subplots(figsize=(9, 4))
    x = pd.to_datetime(done["kickoff"])
    ax.plot(x, done["rps"].expanding().mean(), lw=2, label="model")
    ax.plot(x, done["book_rps"].expanding().mean(), lw=2, ls="--", color="crimson", label="bookmakers")
    ax.set_ylabel("cumulative RPS (lower is better)")
    ax.set_title(f"Live track record: {len(done)} predictions made before kickoff")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(FIG_DIR / "live_track_record.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return True


def _table(df: pd.DataFrame, fmt: dict[str, str]) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "\n".join(
        "| " + " | ".join(fmt.get(c, "{}").format(v) if pd.notna(v) else "" for c, v in row.items()) + " |"
        for _, row in df.iterrows()
    )
    return head + body


def live_section(log: pd.DataFrame) -> str:
    done = log[log["result"].notna()]
    if done.empty:
        n_up = int(log["result"].isna().sum())
        return (f"The live log started in December 2026. {n_up} predictions are locked in and waiting for "
                "kickoff; this section fills in automatically as games are graded.")
    gap = done["rps"].mean() - done["book_rps"].mean()
    verdict = "ahead of" if gap < 0 else "behind"
    text = (f"**{len(done)} graded predictions**, all published before kickoff. Model RPS "
            f"{done['rps'].mean():.4f} vs bookmakers {done['book_rps'].mean():.4f} "
            f"({abs(gap):.4f} {verdict} the market); accuracy {done['correct'].mean():.1%} vs "
            f"{done['book_correct'].mean():.1%}.")
    if (FIG_DIR / "live_track_record.png").exists():
        text += "\n\n![Live track record](reports/figures/live_track_record.png)"
    return text


def markets_table() -> str:
    path = REPORTS_DIR / "markets_backtest.csv"
    if not path.exists():
        return "Run `plpred backtest` to generate."
    m = pd.read_csv(path)
    pct = m["metric"].isin(["accuracy", "hit rate"])
    fmt = lambda v, p: f"{v:.1%}" if p else f"{v:.4f}"
    df = pd.DataFrame({
        "Market": m["market"].str.capitalize(), "Metric": m["metric"].str.capitalize(),
        "Model": [fmt(v, p) for v, p in zip(m["model"], pct)],
        "Benchmark": [f"{fmt(v, p)} ({n})" for v, p, n in zip(m["benchmark"], pct, m["benchmark_name"])],
    })
    return _table(df, {})


def update_readme(summary: pd.DataFrame, ms: pd.DataFrame, history: pd.DataFrame, log: pd.DataFrame) -> None:
    """Rewrite the generated blocks between <!-- NAME:START --> and <!-- NAME:END --> markers."""
    if not README.exists():
        return
    order = ["bookmaker", "ensemble", "logistic", "lightgbm", "dixon_coles", "elo_only", "base_rate"]
    names = {"bookmaker": "Bookmaker consensus (benchmark)", "ensemble": "**Ensemble (this project)**",
             "logistic": "Logistic regression", "lightgbm": "LightGBM", "dixon_coles": "Dixon-Coles goals model",
             "elo_only": "Elo only", "base_rate": "Historical base rates"}
    res = summary.set_index("model").reindex([m for m in order if m in set(summary["model"])]).reset_index()
    res = pd.DataFrame({"Model": res["model"].map(names), "RPS": res["rps"], "Log loss": res["log_loss"],
                        "Accuracy": res["accuracy"]})
    blocks = {
        "RESULTS": _table(res, {"RPS": "{:.4f}", "Log loss": "{:.3f}", "Accuracy": "{:.1%}"})
        + f"\n\n_{int(summary['n'].iloc[0]):,} matches, updated {datetime.now(timezone.utc):%Y-%m-%d}._",
        "MILESTONES": _table(
            ms.rename(columns={"version": "Version", "milestone": "Milestone", "change": "What changed",
                               "rps": "RPS", "gap_to_bookmaker": "Gap to bookmakers"})
            [["Version", "Milestone", "What changed", "RPS", "Gap to bookmakers"]],
            {"RPS": "{:.4f}", "Gap to bookmakers": "{:+.4f}"},
        ),
        "MARKETS": markets_table(),
        "LIVE": live_section(log),
        "VERSIONS": (
            f"{len(history)} training run{'s' if len(history) != 1 else ''} so far, "
            f"{int(history['promoted'].sum())} promoted. "
            "Full history: [`reports/model_history.csv`](reports/model_history.csv)."
            if not history.empty else "No training runs yet."
        ),
    }
    text = README.read_text(encoding="utf-8")
    for name, content in blocks.items():
        text = re.sub(
            rf"(<!-- {name}:START -->)(.*?)(<!-- {name}:END -->)",
            lambda m: f"{m.group(1)}\n{content}\n{m.group(3)}", text, flags=re.S,
        )
    README.write_text(text, encoding="utf-8")


def write_all(registry: list[dict], log: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    history = write_model_history(registry)
    summary_path = REPORTS_DIR / "backtest_summary.csv"
    if not summary_path.exists():
        return
    summary = pd.read_csv(summary_path)
    ms = milestones(summary)
    ms.to_csv(REPORTS_DIR / "milestones.csv", index=False, float_format="%.5f")
    plot_milestones(ms, float(summary.set_index("model").loc["bookmaker", "rps"]))
    plot_live(log)
    update_readme(summary, ms, history, log)
