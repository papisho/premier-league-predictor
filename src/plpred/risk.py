"""Learned Risk pick: which draw or underdog looks most like past upsets.

Two small logistic models, separate from the match ensemble:
  1. does the bookmaker's favourite fail to win?
  2. if so, is it a draw or an underdog win?
Their product scores the two candidate outcomes. The score only ranks candidates; the
probability shown and frozen for a pick is always the match model's own.

Training rows are past matches with an out-of-sample forecast (plpred.history), so the model
learns from results, from what the bookmaker expected and from this project's own predictions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from plpred import history
from plpred.bets import RiskBet, select_risk
from plpred.features.surprise import BOOK_SURPRISE, MODEL_SURPRISE

PROBS, BOOK, KEY = history.PROBS, history.BOOK, history.KEY
SIDES = ["H", "D", "A"]
ODDS = ["odds_h", "odds_d", "odds_a"]
HOLDOUT = 200     # most recent matches used to compare a new risk model with the previous one
MIN_TRAIN = 300   # below this many past matches there is no learned score


def oriented(df: pd.DataFrame) -> pd.DataFrame:
    """Inputs seen from the favourite's side. Without odds, the model's own forecast stands in."""
    p = df[PROBS].to_numpy(float)
    book = df[BOOK].to_numpy(float)
    book = np.where(np.isnan(book).any(axis=1, keepdims=True), p, book)
    home_fav = book[:, 0] >= book[:, 2]
    fav, dog = np.where(home_fav, 0, 2), np.where(home_fav, 2, 0)
    rows = np.arange(len(df))
    out = {
        "fav_home": home_fav.astype(float),
        "fav_p": p[rows, fav], "draw_p": p[:, 1], "dog_p": p[rows, dog],
        "fav_book": book[rows, fav], "draw_book": book[:, 1], "dog_book": book[rows, dog],
    }
    for col in BOOK_SURPRISE + MODEL_SURPRISE:
        if not col.startswith("home_"):
            continue
        stat = col.removeprefix("home_")
        away_col = f"away_{stat}"
        if col not in df.columns or away_col not in df.columns:
            continue
        home, away = df[col].to_numpy(float), df[away_col].to_numpy(float)
        out[f"fav_{stat}"] = np.where(home_fav, home, away)
        out[f"dog_{stat}"] = np.where(home_fav, away, home)
    return pd.DataFrame(out, index=df.index)


def training_rows(features: pd.DataFrame, past: pd.DataFrame | None = None) -> pd.DataFrame:
    """Completed matches that had an out-of-sample forecast and bookmaker odds before kickoff."""
    past = history.load() if past is None else past
    odds = [c for c in ODDS if c in features.columns]
    cols = ["match_id", "kickoff", "target", *KEY, *BOOK, *odds, *BOOK_SURPRISE, *MODEL_SURPRISE]
    df = features[features["target"].notna()][cols].merge(
        past[[*KEY, *PROBS, *BOOK]].rename(columns={c: f"{c}_log" for c in BOOK}), on=KEY, how="inner")
    for c in BOOK:
        df[c] = df[c].fillna(df.pop(f"{c}_log"))
    return df.dropna(subset=[*PROBS, *BOOK]).sort_values("kickoff").reset_index(drop=True)


class RiskModel:
    """P(draw) and P(underdog win), learned from matches where the favourite slipped."""

    def __init__(self, C: float = 0.01):
        self.C = C

    def _pipeline(self):
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
            LogisticRegression(C=self.C, max_iter=2000),
        )

    def fit(self, train: pd.DataFrame) -> "RiskModel":
        x, y = oriented(train), train["target"].to_numpy(int)
        fav = np.where(x["fav_home"] == 1.0, 0, 2)
        upset = y != fav
        self.upset_ = self._pipeline().fit(x, upset.astype(int))
        self.draw_ = self._pipeline().fit(x[upset], (y[upset] == 1).astype(int))
        self.n_train_ = len(train)
        return self

    def scores(self, df: pd.DataFrame) -> list[dict[str, float]]:
        """Per match: a score for the draw and for the underdog's side."""
        x = oriented(df)
        upset = self.upset_.predict_proba(x)[:, 1]
        draw = self.draw_.predict_proba(x)[:, 1]
        dogs = np.where(x["fav_home"] == 1.0, "A", "H")
        return [{"D": u * d, dog: u * (1 - d)} for u, d, dog in zip(upset, draw, dogs)]


def picks(model: RiskModel | None, df: pd.DataFrame) -> list[RiskBet | None]:
    if df.empty:
        return []
    scores = model.scores(df) if model is not None else [None] * len(df)
    return [select_risk(row, s) for row, s in zip(df.to_dict("records"), scores)]


def fit_before(rows: pd.DataFrame, season: int) -> RiskModel | None:
    """Model that has only seen seasons before `season`; None when there is too little history."""
    train = rows[rows["season"] < season]
    return RiskModel().fit(train) if len(train) >= MIN_TRAIN else None


def evaluate(chosen: list[RiskBet | None], df: pd.DataFrame) -> dict:
    """Hit rate of a list of picks, and the return from backing them at average bookmaker odds."""
    y = df["target"].to_numpy(int)
    made = [(i, b) for i, b in enumerate(chosen) if b is not None]
    hits = np.array([SIDES[y[i]] == b.side for i, b in made], dtype=float)
    out = {
        "matches": len(df), "picks": len(made),
        "hit_rate": float(hits.mean()) if len(made) else np.nan,
        "mean_model_p": float(np.mean([b.probability for _, b in made])) if made else np.nan,
        "draw_share": float(np.mean([b.side == "D" for _, b in made])) if made else np.nan,
        "profit_per_unit": np.nan,
    }
    if made and all(c in df.columns for c in ODDS):
        price = df[ODDS].to_numpy(float)[[i for i, _ in made], [SIDES.index(b.side) for _, b in made]]
        priced = ~np.isnan(price)
        if priced.any():
            out["profit_per_unit"] = float((hits[priced] * price[priced] - 1).mean())
    return out


def _fixed(df: pd.DataFrame, chosen: list[RiskBet | None], want: str) -> list[RiskBet | None]:
    """Same matches as `chosen`, but always the draw or always the underdog."""
    fav_home = oriented(df)["fav_home"].to_numpy() == 1.0
    out: list[RiskBet | None] = []
    for row, bet, home in zip(df.to_dict("records"), chosen, fav_home):
        side = "D" if want == "draw" else "A" if home else "H"
        p = float(row[PROBS[SIDES.index(side)]])
        if bet is None:
            out.append(None)
            continue
        label = "Draw" if side == "D" else f"{row['home'] if side == 'H' else row['away']} win"
        out.append(RiskBet(label, side, p, 1 / p, None))
    return out


def walk_forward(rows: pd.DataFrame, seasons: list[int]) -> pd.DataFrame:
    """Learned picks season by season, next to three rules that learn nothing."""
    frames, learned, plain = [], [], []
    for season in seasons:
        test = rows[rows["season"] == season]
        model = fit_before(rows, season)
        if test.empty or model is None:
            continue
        frames.append(test)
        learned += picks(model, test)
        plain += picks(None, test)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    return pd.DataFrame([
        {"rule": "learned", **evaluate(learned, df)},
        {"rule": "highest model probability", **evaluate(plain, df)},
        {"rule": "always the draw", **evaluate(_fixed(df, learned, "draw"), df)},
        {"rule": "always the underdog", **evaluate(_fixed(df, learned, "underdog"), df)},
    ])


def train_candidate(rows: pd.DataFrame, previous: dict | None = None) -> dict:
    """Fit a new risk model and decide whether it replaces the previous one.

    Each artifact carries a probe fitted without its own last HOLDOUT matches. Both probes are
    scored on the newest HOLDOUT matches, which neither has seen.
    """
    if len(rows) < MIN_TRAIN + HOLDOUT:
        return {"promoted": False, "reason": f"only {len(rows)} past forecasts to learn from"}
    recent = rows.tail(HOLDOUT)
    probe = RiskModel().fit(rows.iloc[:-HOLDOUT])
    new = evaluate(picks(probe, recent), recent)
    plain = evaluate(picks(None, recent), recent)
    old = evaluate(picks(previous["probe"], recent), recent) if previous else None

    if old is None:
        promote, reason = True, "no previous risk model"
    else:
        # A side with no picks has hit rate NaN; compare it as zero.
        promote = np.nan_to_num(new["hit_rate"]) >= np.nan_to_num(old["hit_rate"])
        reason = f"hit rate {new['hit_rate']:.3f} vs previous {old['hit_rate']:.3f} on {HOLDOUT} matches"
    return {
        "promoted": bool(promote), "reason": reason, "n_train": len(rows),
        "last_match": str(rows["kickoff"].max()) if "kickoff" in rows.columns else None,
        "picks": new["picks"], "hit_rate": new["hit_rate"],
        "previous_hit_rate": old["hit_rate"] if old else np.nan, "baseline_hit_rate": plain["hit_rate"],
        "model": RiskModel().fit(rows) if promote else None, "probe": probe if promote else None,
    }
