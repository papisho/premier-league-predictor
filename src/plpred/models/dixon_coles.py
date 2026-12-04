"""Dixon-Coles goals model (Dixon & Coles, 1997).

home_goals ~ Poisson(exp(home_adv + attack[home] + defence[away]))
away_goals ~ Poisson(exp(attack[away] + defence[home]))
plus a low-score correction rho for 0-0, 1-0, 0-1 and 1-1. Recent matches are weighted
more heavily (exponential time decay).

Fitting is two-stage for speed: a weighted Poisson MLE with an analytic gradient, then
rho by 1-D likelihood maximisation. The output is a full scoreline grid, from which
every betting market (W/D/L, correct score, over/under, BTTS) is derived.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

from plpred.models.base import Model, normalise

MAX_GOALS = 10


def tau(x: np.ndarray, y: np.ndarray, lam: np.ndarray, mu: np.ndarray, rho: float) -> np.ndarray:
    t = np.ones_like(lam, dtype=float)
    t = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lam * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + mu * rho, t)
    t = np.where((x == 1) & (y == 1), 1 - rho, t)
    return t


def score_grid(lam: float, mu: float, rho: float, max_goals: int = MAX_GOALS) -> np.ndarray:
    """grid[i, j] = P(home scores i, away scores j)."""
    g = np.outer(poisson.pmf(np.arange(max_goals + 1), lam), poisson.pmf(np.arange(max_goals + 1), mu))
    g[0, 0] *= 1 - lam * mu * rho
    g[0, 1] *= 1 + lam * rho
    g[1, 0] *= 1 + mu * rho
    g[1, 1] *= 1 - rho
    return g / g.sum()


def grid_to_hda(grid: np.ndarray) -> np.ndarray:
    return np.array([np.tril(grid, -1).sum(), np.trace(grid), np.triu(grid, 1).sum()])


class DixonColes(Model):
    name = "dixon_coles"
    refit = "weekly"

    def __init__(self, xi: float = 0.0019, window_days: int = 3 * 365, ridge: float = 2.0,
                 promoted_attack: float = -0.25, promoted_defence: float = 0.25):
        self.xi = xi  # decay per day; 0.0019 gives a half-life of about one year
        self.window_days = window_days
        self.ridge = ridge
        self.promoted_prior = (promoted_attack, promoted_defence)

    def fit(self, train: pd.DataFrame) -> "DixonColes":
        train = train[train["fthg"].notna()]
        ref = train["kickoff"].max()
        train = train[train["kickoff"] > ref - pd.Timedelta(days=self.window_days)]
        self.ref_date_ = ref
        teams = sorted(set(train["home"]) | set(train["away"]))
        self.teams_ = {t: i for i, t in enumerate(teams)}
        n = len(teams)

        h = train["home"].map(self.teams_).to_numpy()
        a = train["away"].map(self.teams_).to_numpy()
        x = train["fthg"].to_numpy(float)
        y = train["ftag"].to_numpy(float)
        w = np.exp(-self.xi * (ref - train["kickoff"]).dt.days.to_numpy(float))

        last_season = train["season"].max()
        recent = train[train["season"] == last_season]
        newcomers = set(recent["home"]) - set(train.loc[train["season"] < last_season, "home"])
        prior = np.zeros(2 * n)
        for t in newcomers if train["season"].nunique() > 1 else []:
            prior[self.teams_[t]], prior[n + self.teams_[t]] = self.promoted_prior

        def nll(theta: np.ndarray):
            att, dfn, home = theta[:n], theta[n:2 * n], theta[-1]
            log_lam = home + att[h] + dfn[a]
            log_mu = att[a] + dfn[h]
            lam, mu = np.exp(log_lam), np.exp(log_mu)
            ll = np.sum(w * (x * log_lam - lam + y * log_mu - mu))
            dev = theta[:2 * n] - prior
            loss = -ll + self.ridge * np.sum(dev ** 2)
            rx, ry = w * (x - lam), w * (y - mu)
            g_att = np.bincount(h, rx, n) + np.bincount(a, ry, n)
            g_def = np.bincount(a, rx, n) + np.bincount(h, ry, n)
            grad = -np.concatenate([g_att, g_def, [rx.sum()]])
            grad[:2 * n] += 2 * self.ridge * dev
            return loss, grad

        theta0 = np.concatenate([prior, [0.25]])
        res = minimize(nll, theta0, jac=True, method="L-BFGS-B")
        self.attack_ = res.x[:n]
        self.defence_ = res.x[n:2 * n]
        self.home_ = float(res.x[-1])

        lam = np.exp(self.home_ + self.attack_[h] + self.defence_[a])
        mu = np.exp(self.attack_[a] + self.defence_[h])
        def rho_nll(rho: float) -> float:
            return -np.sum(w * np.log(np.clip(tau(x, y, lam, mu, rho), 1e-10, None)))
        self.rho_ = float(minimize_scalar(rho_nll, bounds=(-0.2, 0.2), method="bounded").x)
        self.default_attack_, self.default_defence_ = self.promoted_prior
        return self

    def _team(self, team: str) -> tuple[float, float]:
        i = self.teams_.get(team)
        if i is None:  # newly promoted with no games in the window
            return self.default_attack_, self.default_defence_
        return self.attack_[i], self.defence_[i]

    def expected_goals(self, df: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(df), 2))
        for k, (home, away) in enumerate(zip(df["home"], df["away"])):
            ah, dh = self._team(home)
            aa, da = self._team(away)
            out[k] = np.exp(self.home_ + ah + da), np.exp(aa + dh)
        return out

    def grids(self, df: pd.DataFrame) -> list[np.ndarray]:
        return [score_grid(lam, mu, self.rho_) for lam, mu in self.expected_goals(df)]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return normalise(np.array([grid_to_hda(g) for g in self.grids(df)]).reshape(-1, 3))

    def ratings(self) -> pd.DataFrame:
        return pd.DataFrame({
            "team": list(self.teams_), "attack": self.attack_, "defence": self.defence_,
        }).assign(strength=lambda d: d["attack"] - d["defence"]).sort_values("strength", ascending=False)
