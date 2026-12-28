"""End-to-end pipeline: ingest -> features -> grade -> retrain -> gate -> predict -> publish."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from plpred import db, features, gameweek as gwmod, history, ingest, progress
from plpred.availability import key_absences
from plpred.config import MODELS_DIR, PREDICTION_LOG, ROOT, SITE_DIR, current_season_start, ensure_dirs
from plpred.evaluate import backtest, diagnostics, markets_backtest
from plpred.evaluate.metrics import rps, score_all
from plpred.features import OUTCOMES
from plpred.bets import (
    freeze_market_picks,
    freeze_risk,
    settle_best_label,
    settle_btts_label,
    settle_goals_label,
    settle_risk_side,
    settle_smart_side,
)
from plpred import risk as risk_mod
from plpred.risk_store import RISK_FILE, current_version as risk_version, load as load_risk, save as save_risk
from plpred.markets import align_grid, summarise
from plpred.teams import canonical
from plpred.models import ENSEMBLE_CANDIDATES, ENSEMBLE_COMPONENTS, FACTORIES, Ensemble
from plpred.models.dixon_coles import DixonColes
from plpred.models.ensemble import fit_weights, select_components
from plpred.models.ensemble import walk_forward as ensemble_walk_forward

log = logging.getLogger(__name__)

REPORTS_DIR = ROOT / "reports"
CURRENT_MODEL = MODELS_DIR / "current.joblib"
CANDIDATE_MODEL = MODELS_DIR / "candidate.joblib"
REGISTRY = MODELS_DIR / "registry.json"
WEIGHTS_FILE = MODELS_DIR / "ensemble_weights.json"
COMPONENTS_FILE = MODELS_DIR / "ensemble_components.json"
BASELINE_SUMMARY = REPORTS_DIR / "backtest_summary_baseline.csv"

BACKTEST_FROM = 2016   # component predictions start here (2016-18 were also used for tuning)
REPORT_FROM = 2019     # headline numbers only use seasons never touched during tuning
GATE_HOLDOUT = 50      # most recent completed matches used to sanity-check a new model
GATE_TOLERANCE = 0.005  # candidate may be at most this much worse on RPS than the live record

LOG_COLUMNS = [
    "match_id", "season", "kickoff", "home", "away", "gameweek", "model_version", "predicted_at",
    "p_h", "p_d", "p_a", "pick", "book_p_h", "book_p_d", "book_p_a",
    "exp_home_goals", "exp_away_goals", "top_score", "top_score_p", "top_scores",
    "p_home_or_draw", "p_away_or_draw", "p_home_or_away",
    "p_over15", "p_under15", "p_over25", "p_under25", "p_over35", "p_under35", "p_btts",
    "best_label", "best_p", "goals_pick", "goals_p", "btts_pick", "btts_p",
    "smart_label", "smart_side", "smart_edge", "smart_model_p", "smart_book_p",
    "risk_label", "risk_side", "risk_p", "risk_return", "risk_model",
    "home_absences", "away_absences",
    "result", "fthg", "ftag", "graded_at", "rps", "correct", "book_rps", "book_correct",
    "best_correct", "goals_correct", "btts_correct", "smart_correct", "risk_correct",
]

BOOK_COLS = ["book_p_h", "book_p_d", "book_p_a"]


def _now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _now_london() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Europe/London").tz_localize(None)


def _completed(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["target"].notna() & (df["season"] >= backtest.TRAIN_FROM)].sort_values("kickoff")


# ---------------------------------------------------------------- backtest

def _closing_line_benchmark(df: pd.DataFrame) -> dict | None:
    """Score opening vs closing bookmaker probabilities where both exist (tougher bar)."""
    cols = ["close_p_h", "close_p_d", "close_p_a", "book_p_h", "book_p_d", "book_p_a", "target"]
    if any(c not in df.columns for c in cols):
        return None
    sub = df.dropna(subset=cols)
    sub = sub[sub["season"] >= REPORT_FROM]
    if sub.empty:
        return None
    y = sub["target"].to_numpy(int)
    return {
        "n": int(len(sub)),
        "opening_rps": rps(sub[["book_p_h", "book_p_d", "book_p_a"]].to_numpy(), y),
        "closing_rps": rps(sub[["close_p_h", "close_p_d", "close_p_a"]].to_numpy(), y),
    }


def _write_improvement_comparison(summary: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    if not BASELINE_SUMMARY.exists():
        summary.to_csv(BASELINE_SUMMARY, index=False)
    baseline = pd.read_csv(BASELINE_SUMMARY).set_index("model")
    current = summary.set_index("model")
    rows = []
    for model in current.index.intersection(baseline.index):
        rows.append({
            "model": model,
            "baseline_rps": baseline.loc[model, "rps"],
            "current_rps": current.loc[model, "rps"],
            "delta_rps": current.loc[model, "rps"] - baseline.loc[model, "rps"],
            "baseline_accuracy": baseline.loc[model, "accuracy"],
            "current_accuracy": current.loc[model, "accuracy"],
        })
    for model in current.index.difference(baseline.index):
        rows.append({
            "model": model, "baseline_rps": np.nan, "current_rps": current.loc[model, "rps"],
            "delta_rps": np.nan, "baseline_accuracy": np.nan,
            "current_accuracy": current.loc[model, "accuracy"],
        })
    pd.DataFrame(rows).sort_values("current_rps").to_csv(
        REPORTS_DIR / "improvement_comparison.csv", index=False, float_format="%.5f"
    )


def write_miss_report(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """What the misses have in common, for the backtest and for the frozen live log."""
    df = db.read_table("features") if df is None else df
    past = history.load()
    past = past[past["season"] >= REPORT_FROM]
    report = pd.concat([
        diagnostics.miss_patterns(past[past["source"] == "backtest"], df, f"walk-forward {REPORT_FROM}+"),
        diagnostics.miss_patterns(past[past["source"] == "live"], df, "live log"),
    ], ignore_index=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    report.to_csv(REPORTS_DIR / "miss_patterns.csv", index=False, float_format="%.4f")
    return report


def feature_gate() -> pd.DataFrame:
    """Do the surprise features improve the match model? Informs features.USE_SURPRISE."""
    report = diagnostics.surprise_gate(
        db.read_table("features"), BACKTEST_FROM, REPORT_FROM, current_season_start())
    REPORTS_DIR.mkdir(exist_ok=True)
    report.to_csv(REPORTS_DIR / "feature_gate.csv", index=False, float_format="%.5f")
    return report


def run_backtest() -> pd.DataFrame:
    df = db.read_table("features")
    seasons = list(range(BACKTEST_FROM, current_season_start() + 1))
    preds = backtest.walk_forward(FACTORIES, df, seasons)

    completed_for_select = preds[(preds["season"] >= REPORT_FROM) & (preds["season"] < current_season_start())]
    components = select_components(completed_for_select, ENSEMBLE_CANDIDATES, max_k=3) or list(ENSEMBLE_COMPONENTS)
    ens = ensemble_walk_forward(preds, components, list(range(REPORT_FROM, seasons[-1] + 1)))
    preds = pd.concat([preds, ens.drop(columns="weights")], ignore_index=True)
    db.write_table("backtest_preds", preds)
    history.save_oos(preds, df)
    write_miss_report(df)

    report = preds[preds["season"] >= REPORT_FROM]
    REPORTS_DIR.mkdir(exist_ok=True)
    summary = backtest.summarise(report)
    summary.to_csv(REPORTS_DIR / "backtest_summary.csv", index=False)
    progress.append_backtest_history(summary)
    backtest.summarise(report, by_season=True).to_csv(REPORTS_DIR / "backtest_by_season.csv", index=False)
    ens[["season", "weights"]].drop_duplicates().to_csv(REPORTS_DIR / "ensemble_weights_by_season.csv", index=False)
    _write_improvement_comparison(summary)

    closing = _closing_line_benchmark(df[df["target"].notna()])
    if closing:
        pd.DataFrame([closing]).to_csv(REPORTS_DIR / "closing_line_benchmark.csv", index=False, float_format="%.5f")
        log.info("closing-line benchmark: %s", closing)

    feature_gate().to_csv(REPORTS_DIR / "feature_gate.csv", index=False, float_format="%.5f")

    _, markets = markets_backtest.run(df, list(range(REPORT_FROM, seasons[-1] + 1)))
    markets.to_csv(REPORTS_DIR / "markets_backtest.csv", index=False, float_format="%.4f")

    rows = risk_mod.training_rows(df)
    risk_report = risk_mod.walk_forward(rows, list(range(REPORT_FROM, seasons[-1] + 1)))
    if not risk_report.empty:
        risk_report.to_csv(REPORTS_DIR / "risk_backtest.csv", index=False, float_format="%.4f")

    completed_seasons = preds[preds["season"] < current_season_start()]
    weights = fit_weights(completed_seasons, components)
    ensure_dirs()
    COMPONENTS_FILE.write_text(json.dumps(components, indent=2))
    WEIGHTS_FILE.write_text(json.dumps(weights, indent=2))
    log.info("production ensemble components=%s weights=%s", components, weights)
    return summary


# ---------------------------------------------------------------- training and promotion gate

def _ensemble_components() -> list[str]:
    if COMPONENTS_FILE.exists():
        return json.loads(COMPONENTS_FILE.read_text())
    return list(ENSEMBLE_COMPONENTS)


def _ensemble_weights() -> dict[str, float]:
    components = _ensemble_components()
    if WEIGHTS_FILE.exists():
        weights = json.loads(WEIGHTS_FILE.read_text())
        if set(weights) == set(components):
            return weights
    return {name: 1 / len(components) for name in components}


def build_ensemble() -> Ensemble:
    components = _ensemble_components()
    weights = _ensemble_weights()
    return Ensemble({name: FACTORIES[name]() for name in components}, weights)


def _registry() -> list[dict]:
    return json.loads(REGISTRY.read_text()) if REGISTRY.exists() else []


def current_version() -> str | None:
    promoted = [r for r in _registry() if r["promoted"]]
    return promoted[-1]["version"] if promoted and CURRENT_MODEL.exists() else None


def retrain() -> dict:
    """Train a candidate on all completed matches, then decide whether it replaces the live model.

    The gate trains a second copy without the last GATE_HOLDOUT matches and compares its RPS
    on them against the RPS the live model actually achieved on those same matches, using
    the frozen predictions in the log. Both numbers are genuinely out of sample.
    """
    data = _completed(db.read_table("features"))
    holdout = data.tail(GATE_HOLDOUT)
    probe = build_ensemble().fit(data.iloc[:-GATE_HOLDOUT])
    cand_rps = rps(probe.predict_proba(holdout), holdout["target"].to_numpy(int))

    live_rps, overlap = None, 0
    if PREDICTION_LOG.exists() and current_version():
        logged = pd.read_csv(PREDICTION_LOG)
        logged = logged[logged["result"].notna() & logged["match_id"].isin(holdout["match_id"])]
        overlap = len(logged)
        if overlap >= 10:
            y = logged["result"].map({k: i for i, k in enumerate(OUTCOMES)}).to_numpy(int)
            live_rps = rps(logged[["p_h", "p_d", "p_a"]].to_numpy(), y)

    if current_version() is None:
        promote, reason = True, "no live model yet"
    elif live_rps is None:
        promote, reason = True, f"only {overlap} logged predictions to compare against"
    else:
        promote = cand_rps <= live_rps + GATE_TOLERANCE
        reason = f"candidate {cand_rps:.4f} vs live {live_rps:.4f} on {overlap} matches"

    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    entry = {
        "version": version, "trained_at": _now_utc(), "n_train": int(len(data)),
        "last_match": str(data["kickoff"].max()), "weights": _ensemble_weights(),
        "gate_holdout_rps": round(cand_rps, 5), "gate_live_rps": None if live_rps is None else round(live_rps, 5),
        "promoted": bool(promote), "reason": reason,
    }
    if promote:
        model = build_ensemble().fit(data)
        model.version = version
        ensure_dirs()
        joblib.dump(model, CURRENT_MODEL)
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(_registry() + [entry], indent=2))
    log.info("retrain: promoted=%s (%s)", promote, reason)
    return entry


def load_current() -> Ensemble:
    if not CURRENT_MODEL.exists():
        raise FileNotFoundError("No trained model. Run `plpred retrain` first.")
    return joblib.load(CURRENT_MODEL)


# ---------------------------------------------------------------- predictions log

TEXT_COLUMNS = [
    "match_id", "home", "away", "model_version", "predicted_at", "pick", "top_score",
    "top_scores", "best_label", "goals_pick", "btts_pick", "smart_label", "smart_side",
    "risk_label", "risk_side", "risk_model",
    "home_absences", "away_absences", "result", "graded_at",
]


def _read_log() -> pd.DataFrame:
    if PREDICTION_LOG.exists():
        df = pd.read_csv(PREDICTION_LOG, parse_dates=["kickoff"], dtype={c: object for c in TEXT_COLUMNS})
        df = df.reindex(columns=LOG_COLUMNS)
        # New text columns missing from older CSVs arrive as float NaN after reindex.
        for c in TEXT_COLUMNS:
            df[c] = df[c].astype(object)
        cleaned = canonicalize_prediction_log(df)
        if len(cleaned) != len(df) or not cleaned["match_id"].equals(df["match_id"].reset_index(drop=True)):
            _write_log(cleaned)
            log.info("canonicalized prediction log (%d -> %d rows)", len(df), len(cleaned))
        return cleaned.reindex(columns=LOG_COLUMNS)
    return pd.DataFrame(columns=LOG_COLUMNS)


def _write_log(df: pd.DataFrame) -> None:
    PREDICTION_LOG.parent.mkdir(parents=True, exist_ok=True)
    df = df.reindex(columns=LOG_COLUMNS).sort_values(["kickoff", "home"])
    df.to_csv(PREDICTION_LOG, index=False, float_format="%.4f")


def canonicalize_prediction_log(logged: pd.DataFrame) -> pd.DataFrame:
    """Collapse Sunderland AFC / Hull City AFC style duplicates onto football-data names."""
    if logged is None or logged.empty:
        return logged
    out = logged.copy()
    out["home"] = out["home"].map(lambda x: canonical(str(x)) if pd.notna(x) else x)
    out["away"] = out["away"].map(lambda x: canonical(str(x)) if pd.notna(x) else x)
    kick = pd.to_datetime(out["kickoff"], errors="coerce")
    out["match_id"] = kick.dt.strftime("%Y%m%d") + "_" + out["home"].astype(str) + "_" + out["away"].astype(str)
    out["_graded"] = out["result"].notna().astype(int) if "result" in out.columns else 0
    if "predicted_at" in out.columns:
        out = out.sort_values(["match_id", "_graded", "predicted_at"], ascending=[True, False, True])
    else:
        out = out.sort_values(["match_id", "_graded"], ascending=[True, False])
    out = out.drop_duplicates("match_id", keep="first").drop(columns=["_graded"], errors="ignore")
    return out.reset_index(drop=True)


def _fpl_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    fx = db.read_table("fpl_fixtures") if db.table_exists("fpl_fixtures") else pd.DataFrame()
    events = db.read_table("fpl_events") if db.table_exists("fpl_events") else pd.DataFrame()
    return fx, events


def backfill_prediction_gameweeks() -> pd.DataFrame:
    """Fill missing gameweek on the public log from FPL fixtures."""
    logged = _read_log()
    fpl_fx, _ = _fpl_tables()
    updated = gwmod.backfill_log_gameweeks(logged, fpl_fx)
    before_na = int(logged["gameweek"].isna().sum()) if "gameweek" in logged.columns and not logged.empty else -1
    after_na = int(updated["gameweek"].isna().sum()) if not updated.empty else 0
    if before_na < 0 or after_na < before_na or list(logged.columns) != list(updated.columns):
        _write_log(updated)
        log.info("backfilled gameweek on prediction log (%s missing -> %s)", before_na, after_na)
    return updated


def predict_upcoming() -> pd.DataFrame:
    """Predict remaining fixtures in the open gameweek only.

    Predictions for games that have kicked off are frozen. Future gameweeks are not
    scored until the open week is fully graded.
    """
    existing = backfill_prediction_gameweeks()
    fpl_fx, events = _fpl_tables()
    open_gw = gwmod.resolve_open_gameweek(events, fpl_fx, existing)
    if open_gw is None:
        log.info("no open gameweek to predict")
        return existing

    df = db.read_table("features")
    upcoming = df[df["is_fixture"] & (df["kickoff"] > _now_london())].copy()
    if "gameweek" in upcoming.columns:
        upcoming = upcoming[upcoming["gameweek"] == open_gw]
    else:
        log.warning("features lack gameweek; refusing to predict all future fixtures")
        upcoming = upcoming.head(0)
    if upcoming.empty:
        log.info("no remaining fixtures in open gameweek %s", open_gw)
        return existing

    model = load_current()
    for component in model.components.values():
        # A live model saved before the no-odds fit existed gets one now; its main fit is untouched.
        if getattr(component, "needs_fallback", False):
            component.fit_fallback(_completed(df))
    no_odds = int(upcoming["book_p_h"].isna().sum())
    if no_odds:
        log.warning("%d of %d fixtures have no bookmaker odds; using the no-odds fit for them", no_odds, len(upcoming))
    probs = model.predict_proba(upcoming)
    dc: DixonColes = model.components["dixon_coles"]
    grids = [align_grid(g, p) for g, p in zip(dc.grids(upcoming), probs)]

    absences = pd.DataFrame()
    if db.table_exists("fpl_players"):
        absences = key_absences(db.read_table("fpl_players")).set_index("team")

    def absent(team: str) -> str:
        if absences.empty or team not in absences.index:
            return ""
        row = absences.loc[team]
        return row["absent_names"] if row["absent_key_players"] else ""

    risk_art = load_risk()
    risk_model = risk_art["model"] if risk_art else None
    rver = risk_art.get("version", "none") if risk_art else "none"
    if not existing.empty:
        saved = existing[["match_id", *BOOK_COLS]].drop_duplicates("match_id", keep="last")
        upcoming = upcoming.merge(saved, on="match_id", how="left", suffixes=("", "_saved"))
        for col in BOOK_COLS:
            upcoming[col] = upcoming[col].fillna(upcoming[f"{col}_saved"])
        upcoming = upcoming.drop(columns=[f"{col}_saved" for col in BOOK_COLS])

    rows = []
    for (_, m), p, grid in zip(upcoming.iterrows(), probs, grids):
        markets = summarise(grid)
        row = {
            "match_id": m["match_id"], "season": m["season"], "kickoff": m["kickoff"],
            "home": m["home"], "away": m["away"],
            "gameweek": int(m["gameweek"]) if pd.notna(m.get("gameweek")) else open_gw,
            "model_version": getattr(model, "version", "unknown"), "predicted_at": _now_utc(),
            "p_h": p[0], "p_d": p[1], "p_a": p[2], "pick": OUTCOMES[int(np.argmax(p))],
            "book_p_h": m["book_p_h"], "book_p_d": m["book_p_d"], "book_p_a": m["book_p_a"],
            "home_absences": absent(m["home"]), "away_absences": absent(m["away"]),
            **markets,
        }
        row.update(freeze_market_picks(row))
        frame = _risk_input_frame(m, pd.Series(row))
        risk_bet = risk_mod.picks(risk_model, frame)[0]
        row.update(freeze_risk(risk_bet, rver))
        rows.append(row)
    fresh = pd.DataFrame(rows)
    _write_log(merge_predictions(existing, fresh, _now_london()))
    log.info("predicted %d fixtures for gameweek %s", len(fresh), open_gw)
    return fresh


def merge_predictions(existing: pd.DataFrame, fresh: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Fresh predictions replace earlier ones only for games that have not kicked off yet."""
    fresh = fresh[pd.to_datetime(fresh["kickoff"]) > now].copy()
    if not fresh.empty and not existing.empty:
        prior = existing.set_index("match_id")
        for idx, row in fresh.iterrows():
            mid = row["match_id"]
            if mid not in prior.index:
                continue
            old = prior.loc[mid]
            if isinstance(old, pd.DataFrame):
                old = old.iloc[-1]
            for col in BOOK_COLS:
                if col in fresh.columns and pd.isna(row[col]) and pd.notna(old.get(col)):
                    fresh.at[idx, col] = old[col]
    kicked_off = pd.to_datetime(existing["kickoff"]) <= now
    keep = existing[kicked_off | ~existing["match_id"].isin(fresh["match_id"])]
    return pd.concat([keep, fresh], ignore_index=True) if not keep.empty else fresh.reset_index(drop=True)


def _risk_input_frame(feat: pd.Series, log_row: pd.Series) -> pd.DataFrame:
    """Feature row plus the frozen 1X2 probabilities and odds from the prediction log."""
    row = feat.to_dict()
    for col in [*history.PROBS, *BOOK_COLS]:
        if col in log_row.index and pd.notna(log_row.get(col)):
            row[col] = log_row[col]
    return pd.DataFrame([row])


def _missing_market_pick(series: pd.Series) -> pd.Series:
    return series.isna() | (series.astype(str).str.strip() == "") | (series.astype(str) == "nan")


def backfill_market_picks(logged: pd.DataFrame) -> pd.DataFrame:
    """Freeze Best / Goals / BTTS / Smart picks from existing probability columns.

    Smart is only filled when book odds already exist on the row; otherwise left null.
    """
    if logged.empty:
        return logged
    out = logged.copy()
    for col in ("best_label", "goals_pick", "btts_pick", "smart_label", "smart_side"):
        if col not in out.columns:
            out[col] = pd.NA
        out[col] = out[col].astype(object)
    for col in ("best_p", "goals_p", "btts_p", "smart_edge", "smart_model_p", "smart_book_p"):
        if col not in out.columns:
            out[col] = np.nan
    need = (
        _missing_market_pick(out["best_label"])
        | _missing_market_pick(out["goals_pick"])
        | _missing_market_pick(out["btts_pick"])
        | _missing_market_pick(out["smart_side"])
    )
    if not need.any():
        return out
    for idx in out.index[need]:
        frozen = freeze_market_picks(out.loc[idx])
        for key, val in frozen.items():
            if key not in out.columns:
                continue
            if _missing_market_pick(pd.Series([out.at[idx, key]])).iloc[0]:
                out.at[idx, key] = val
    return out


def backfill_risk_picks(logged: pd.DataFrame, feats: pd.DataFrame | None = None) -> pd.DataFrame:
    """Honest Risk backfill: only rows without ``risk_model``, using a model fit before that season."""
    if logged.empty:
        return logged
    out = logged.copy()
    for col in ("risk_label", "risk_side", "risk_model"):
        if col not in out.columns:
            out[col] = pd.NA
        out[col] = out[col].astype(object)
    for col in ("risk_p", "risk_return", "risk_correct"):
        if col not in out.columns:
            out[col] = np.nan
    need = _missing_market_pick(out["risk_model"])
    if not need.any():
        return out
    feats = db.read_table("features") if feats is None else feats
    feat_idx = feats.set_index("match_id")
    train_rows = risk_mod.training_rows(feats)
    for season in sorted(out.loc[need, "season"].dropna().unique()):
        model = risk_mod.fit_before(train_rows, int(season))
        stamp = f"backfill-{int(season)}"
        for idx in out.index[need & (out["season"] == season)]:
            mid = out.at[idx, "match_id"]
            if mid not in feat_idx.index:
                out.at[idx, "risk_model"] = stamp
                continue
            frame = _risk_input_frame(feat_idx.loc[mid], out.loc[idx])
            bet = risk_mod.picks(model, frame)[0]
            for key, val in freeze_risk(bet, stamp).items():
                out.at[idx, key] = val
    return out


def retrain_risk() -> dict:
    """Refit the Risk model after graded weeks; promote only if holdout hit rate does not fall."""
    rows = risk_mod.training_rows(db.read_table("features"))
    prev = load_risk()
    cand = risk_mod.train_candidate(rows, prev)
    entry = {k: v for k, v in cand.items() if k not in ("model", "probe")}
    if cand.get("promoted") and cand.get("model") is not None:
        version = save_risk(cand["model"], cand["probe"], meta=entry)
        entry["version"] = version
        log.info("risk model promoted: %s (%s)", version, cand["reason"])
    else:
        entry["version"] = risk_version()
        log.info("risk model not promoted: %s", cand["reason"])
    REPORTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame([entry]).to_csv(REPORTS_DIR / "risk_training.csv", index=False)
    return entry


def _settle_secondary_row(row: pd.Series) -> dict[str, float]:
    """Settle frozen secondary picks when FT score is known."""
    out = {
        "best_correct": np.nan, "goals_correct": np.nan,
        "btts_correct": np.nan, "smart_correct": np.nan, "risk_correct": np.nan,
    }
    if pd.isna(row.get("fthg")) or pd.isna(row.get("ftag")) or pd.isna(row.get("result")):
        return out
    fthg, ftag = float(row["fthg"]), float(row["ftag"])
    result = str(row["result"])
    home, away = str(row["home"]), str(row["away"])

    if not _missing_market_pick(pd.Series([row.get("best_label")])).iloc[0]:
        hit = settle_best_label(
            str(row["best_label"]), home=home, away=away, result=result, fthg=fthg, ftag=ftag,
        )
        if hit is not None:
            out["best_correct"] = float(hit)

    if not _missing_market_pick(pd.Series([row.get("goals_pick")])).iloc[0]:
        hit = settle_goals_label(str(row["goals_pick"]), fthg + ftag)
        if hit is not None:
            out["goals_correct"] = float(hit)

    if not _missing_market_pick(pd.Series([row.get("btts_pick")])).iloc[0]:
        hit = settle_btts_label(str(row["btts_pick"]), fthg, ftag)
        if hit is not None:
            out["btts_correct"] = float(hit)

    if not _missing_market_pick(pd.Series([row.get("smart_side")])).iloc[0]:
        hit = settle_smart_side(str(row["smart_side"]), result)
        if hit is not None:
            out["smart_correct"] = float(hit)

    if not _missing_market_pick(pd.Series([row.get("risk_side")])).iloc[0]:
        hit = settle_risk_side(str(row["risk_side"]), result)
        if hit is not None:
            out["risk_correct"] = float(hit)
    return out


def _apply_secondary_grades(df: pd.DataFrame, mask: pd.Series | None = None) -> pd.DataFrame:
    out = df.copy()
    for col in ("best_correct", "goals_correct", "btts_correct", "smart_correct", "risk_correct"):
        if col not in out.columns:
            out[col] = np.nan
    rows = out.index if mask is None else out.index[mask]
    for idx in rows:
        settled = _settle_secondary_row(out.loc[idx])
        for key, val in settled.items():
            out.at[idx, key] = val
    return out


def grade() -> pd.DataFrame:
    """Attach final results to logged predictions. Matches are joined on season + teams, so a
    prediction still gets graded if the game was rescheduled to a different date."""
    logged = backfill_risk_picks(backfill_market_picks(_read_log()))
    if logged.empty:
        return logged
    results = db.read_table("matches")[["season", "home", "away", "ftr", "fthg", "ftag"]]
    merged = logged.merge(results, on=["season", "home", "away"], how="left", suffixes=("", "_new"))
    todo = merged["result"].isna() & merged["ftr"].notna()
    if todo.any():
        y = merged.loc[todo, "ftr"].map({k: i for i, k in enumerate(OUTCOMES)}).to_numpy(int)
        p = merged.loc[todo, ["p_h", "p_d", "p_a"]].to_numpy(float)
        b = merged.loc[todo, ["book_p_h", "book_p_d", "book_p_a"]].to_numpy(float)
        merged.loc[todo, "result"] = merged.loc[todo, "ftr"]
        merged.loc[todo, "fthg"] = merged.loc[todo, "fthg_new"]
        merged.loc[todo, "ftag"] = merged.loc[todo, "ftag_new"]
        merged.loc[todo, "graded_at"] = _now_utc()
        merged.loc[todo, "rps"] = [rps(p[i:i + 1], y[i:i + 1]) for i in range(len(y))]
        merged.loc[todo, "correct"] = (p.argmax(axis=1) == y).astype(int)
        has_book = ~np.isnan(b).any(axis=1)
        merged.loc[todo, "book_rps"] = [rps(b[i:i + 1], y[i:i + 1]) if has_book[i] else np.nan for i in range(len(y))]
        merged.loc[todo, "book_correct"] = np.where(has_book, (np.nan_to_num(b).argmax(axis=1) == y), np.nan)
        log.info("graded %d predictions", int(todo.sum()))

    # Settle secondary markets for any FT row missing those grades (includes GW14 backfill).
    for col in ("best_correct", "goals_correct", "btts_correct", "smart_correct", "risk_correct"):
        if col not in merged.columns:
            merged[col] = np.nan
    need_secondary = merged["result"].notna() & (
        merged["best_correct"].isna()
        | merged["goals_correct"].isna()
        | merged["btts_correct"].isna()
        | (
            ~_missing_market_pick(merged["smart_side"]) & merged["smart_correct"].isna()
            if "smart_side" in merged.columns
            else False
        )
        | (
            ~_missing_market_pick(merged["risk_side"]) & merged["risk_correct"].isna()
            if "risk_side" in merged.columns
            else False
        )
    )
    merged = _apply_secondary_grades(merged, need_secondary)
    _write_log(merged)
    return merged.reindex(columns=LOG_COLUMNS)


def _binary_market_stats(done: pd.DataFrame, pick_col: str, p_col: str, correct_col: str) -> dict | None:
    sub = done.dropna(subset=[correct_col])
    if sub.empty or pick_col not in sub.columns:
        return None
    correct = sub[correct_col].astype(float)
    stats = {
        "n": int(len(sub)),
        "accuracy": float(correct.mean()),
        "mean_quoted_p": float(sub[p_col].astype(float).mean()) if p_col in sub.columns else None,
    }
    hits = sub[correct == 1.0]
    misses = sub[correct == 0.0]
    if p_col in sub.columns:
        stats["mean_quoted_p_hits"] = float(hits[p_col].astype(float).mean()) if len(hits) else None
        stats["mean_quoted_p_misses"] = float(misses[p_col].astype(float).mean()) if len(misses) else None
    return stats


def track_record(logged: pd.DataFrame | None = None) -> dict:
    logged = _read_log() if logged is None else logged
    done = logged[logged["result"].notna()]
    if done.empty:
        return {"n": 0}
    y = done["result"].map({k: i for i, k in enumerate(OUTCOMES)}).to_numpy(int)
    model = score_all(done[["p_h", "p_d", "p_a"]].to_numpy(float), y)
    book = done.dropna(subset=["book_p_h"])
    yb = book["result"].map({k: i for i, k in enumerate(OUTCOMES)}).to_numpy(int)
    return {
        "n": model["n"],
        "model": model,
        "bookmaker": score_all(book[["book_p_h", "book_p_d", "book_p_a"]].to_numpy(float), yb) if len(book) else None,
        "markets": {
            "best": _binary_market_stats(done, "best_label", "best_p", "best_correct"),
            "btts": _binary_market_stats(done, "btts_pick", "btts_p", "btts_correct"),
            "goals": _binary_market_stats(done, "goals_pick", "goals_p", "goals_correct"),
            "smart": _binary_market_stats(done, "smart_label", "smart_model_p", "smart_correct"),
            "risk": _binary_market_stats(done, "risk_label", "risk_p", "risk_correct"),
        },
    }


def publish() -> None:
    """Static JSON for the website (Streamlit reads the CSVs directly; a custom frontend can use these)."""
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    logged = backfill_prediction_gameweeks()
    fpl_fx, events = _fpl_tables()
    open_gw = gwmod.resolve_open_gameweek(events, fpl_fx, logged)
    predicted_gw = None
    if not logged.empty and "gameweek" in logged.columns:
        ungraded = logged[logged["result"].isna() & logged["gameweek"].notna()]
        if not ungraded.empty:
            predicted_gw = int(ungraded["gameweek"].min())
        elif open_gw is not None:
            predicted_gw = open_gw

    # Site "upcoming" = ungraded open-GW matches (still shown after kickoff until graded).
    upcoming = logged[logged["result"].isna()].copy()
    if open_gw is not None and "gameweek" in upcoming.columns:
        upcoming = upcoming[upcoming["gameweek"] == open_gw]
    payload = json.loads(upcoming.to_json(orient="records", date_format="iso"))
    (SITE_DIR / "predictions.json").write_text(json.dumps(
        {
            "generated_at": _now_utc(),
            "model_version": current_version(),
            "open_gameweek": open_gw,
            "matches": payload,
        },
        indent=2,
    ))
    season = int(current_season_start())
    if not logged.empty and "season" in logged.columns and logged["season"].notna().any():
        season = int(logged["season"].max())
    gw_payload = gwmod.build_gameweeks_payload(
        season=season,
        open_gw=open_gw,
        predicted_gw=predicted_gw,
        events=events,
        fpl_fx=fpl_fx,
        logged=logged,
        generated_at=_now_utc(),
    )
    (SITE_DIR / "gameweeks.json").write_text(json.dumps(gw_payload, indent=2, default=str))
    (SITE_DIR / "track_record.json").write_text(json.dumps(
        {"generated_at": _now_utc(), **track_record(logged)}, indent=2))
    if CURRENT_MODEL.exists():
        team_ratings().to_csv(SITE_DIR / "ratings.csv", index=False, float_format="%.4f")
    # Headlines for the site right column; failures write an empty payload and never abort publish.
    from plpred.ingest import news as news_ingest
    news_ingest.write_news()
    progress.write_all(_registry(), logged)


def team_ratings() -> pd.DataFrame:
    """Current-season teams: Dixon-Coles attack/defence from the live model plus latest Elo."""
    df = db.read_table("features")
    season = df[df["season"] == df["season"].max()]
    long = pd.concat([
        season[["kickoff", "home", "elo_home"]].set_axis(["kickoff", "team", "elo"], axis=1),
        season[["kickoff", "away", "elo_away"]].set_axis(["kickoff", "team", "elo"], axis=1),
    ]).sort_values("kickoff")
    long["team"] = long["team"].map(canonical)
    elo = long.groupby("team")["elo"].last()
    model = load_current()
    if "dixon_coles" in model.components:
        dc_model = model.components["dixon_coles"]
    else:
        dc_model = DixonColes().fit(_completed(df))
    dc = dc_model.ratings().copy()
    dc["team"] = dc["team"].map(canonical)
    dc = dc.groupby("team", as_index=False).mean(numeric_only=True).set_index("team")
    out = dc.reindex(elo.index).join(elo).reset_index()
    out = out.drop_duplicates("team", keep="first")
    return out.sort_values("strength", ascending=False)


def train_candidate() -> dict:
    """Train the improved ensemble into candidate.joblib without replacing the live model.

    Plan C: keep the live model until this weekend's locked predictions are graded.
    """
    data = _completed(db.read_table("features"))
    model = build_ensemble().fit(data)
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model.version = f"candidate-{version}"
    ensure_dirs()
    joblib.dump(model, CANDIDATE_MODEL)
    meta = {
        "version": model.version,
        "trained_at": _now_utc(),
        "n_train": int(len(data)),
        "last_match": str(data["kickoff"].max()),
        "components": _ensemble_components(),
        "weights": _ensemble_weights(),
        "promoted": False,
        "reason": "candidate only; promote after weekend grading (plan C)",
    }
    (MODELS_DIR / "candidate_meta.json").write_text(json.dumps(meta, indent=2))
    log.info("saved candidate %s (live model unchanged)", model.version)
    return meta


def promote_candidate() -> dict:
    """Replace the live model with the saved candidate. Call only after weekend grading."""
    if not CANDIDATE_MODEL.exists():
        raise FileNotFoundError("No candidate.joblib. Run train_candidate / backtest first.")
    ensure_dirs()
    model = joblib.load(CANDIDATE_MODEL)
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model.version = version
    joblib.dump(model, CURRENT_MODEL)
    entry = {
        "version": version,
        "trained_at": _now_utc(),
        "n_train": None,
        "last_match": None,
        "weights": _ensemble_weights(),
        "gate_holdout_rps": None,
        "gate_live_rps": None,
        "promoted": True,
        "reason": "manual promote_candidate after weekend grading",
    }
    if (MODELS_DIR / "candidate_meta.json").exists():
        meta = json.loads((MODELS_DIR / "candidate_meta.json").read_text())
        entry["n_train"] = meta.get("n_train")
        entry["last_match"] = meta.get("last_match")
        entry["reason"] = f"promoted candidate {meta.get('version')}"
    REGISTRY.write_text(json.dumps(_registry() + [entry], indent=2))
    log.info("promoted candidate to live model %s", version)
    return entry


# ---------------------------------------------------------------- one-shot

def _has_new_results() -> bool:
    entries = _registry()
    if not entries or current_version() is None:
        return True
    last_trained = entries[-1]["last_match"]
    return str(_completed(db.read_table("features"))["kickoff"].max()) != last_trained


def latest_gradable_gameweek(logged: pd.DataFrame) -> int | None:
    """Highest gameweek that has at least one graded prediction row."""
    if logged is None or logged.empty or "gameweek" not in logged.columns:
        return None
    graded = logged[logged["result"].notna() & logged["gameweek"].notna()]
    if graded.empty:
        return None
    return int(graded["gameweek"].max())


def should_retrain_end_of_gw(
    logged: pd.DataFrame,
    fpl_fx: pd.DataFrame,
    *,
    has_new_results: bool,
    bootstrap: bool = False,
) -> tuple[bool, str]:
    """Retrain only after the latest graded gameweek is fully finished (plan C / end-of-GW).

    Mid-week runs still grade Saturday results for Track record, but do not retrain or
    unlock the next slate until every fixture in that week is provisional FT + graded.
    """
    if bootstrap:
        return True, "bootstrap: no live model yet"
    if not has_new_results:
        return False, "no new results since last training"
    gw = latest_gradable_gameweek(logged)
    if gw is None:
        return False, "no graded gameweek yet"
    if not gwmod.gameweek_complete(gw, fpl_fx, logged):
        return False, f"waiting for gameweek {gw} to finish and grade"
    return True, f"gameweek {gw} complete with new results"


def update(full_backtest: bool = False) -> dict:
    counts = ingest.run()
    features.run()
    grade()
    if full_backtest or not WEIGHTS_FILE.exists():
        run_backtest()

    logged = _read_log()
    fpl_fx, _events = _fpl_tables()
    bootstrap = current_version() is None
    risk_entry: dict = {"skipped": "match model not retrained this run"}
    if full_backtest:
        entry = retrain()
        entry = {**entry, "gate": "full_backtest"}
        risk_entry = retrain_risk()
    else:
        ok, reason = should_retrain_end_of_gw(
            logged, fpl_fx, has_new_results=_has_new_results(), bootstrap=bootstrap,
        )
        if ok:
            entry = retrain()
            entry = {**entry, "gate": reason}
            risk_entry = retrain_risk()
        else:
            entry = {"skipped": reason}
            log.info("retrain skipped: %s", reason)
            if not RISK_FILE.exists():
                risk_entry = retrain_risk()

    # Predict remaining fixtures in the open GW (or the next GW once it advances).
    fresh = predict_upcoming()
    publish()
    return {"ingested": counts, "retrain": entry, "risk_retrain": risk_entry, "predicted": int(len(fresh))}
