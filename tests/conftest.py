import numpy as np
import pandas as pd
import pytest


def make_games(n_seasons: int = 3, seed: int = 0) -> pd.DataFrame:
    """Synthetic double round-robin seasons for 6 teams with known strengths."""
    rng = np.random.default_rng(seed)
    teams = ["A", "B", "C", "D", "E", "F"]
    attack = dict(zip(teams, [0.4, 0.2, 0.0, 0.0, -0.2, -0.4]))
    defence = dict(zip(teams, [-0.3, -0.1, 0.0, 0.0, 0.1, 0.3]))
    rows = []
    for s in range(n_seasons):
        day = pd.Timestamp(f"{2010 + s}-08-15")
        for h in teams:
            for a in teams:
                if h == a:
                    continue
                lam = np.exp(0.25 + attack[h] + defence[a])
                mu = np.exp(attack[a] + defence[h])
                x, y = rng.poisson(lam), rng.poisson(mu)
                rows.append({
                    "season": 2010 + s, "kickoff": day, "date": day.normalize(), "home": h, "away": a,
                    "fthg": float(x), "ftag": float(y), "ftr": "H" if x > y else "D" if x == y else "A",
                    "hs": 10.0, "as_": 8.0, "hst": 4.0, "ast": 3.0, "hxg": np.nan, "axg": np.nan,
                    "odds_h": 2.0, "odds_d": 3.4, "odds_a": 4.0, "odds_over25": 1.9, "odds_under25": 1.9,
                })
                day += pd.Timedelta(days=3)
    df = pd.DataFrame(rows)
    df["match_id"] = df["kickoff"].dt.strftime("%Y%m%d") + "_" + df["home"] + "_" + df["away"]
    return df


@pytest.fixture
def games() -> pd.DataFrame:
    return make_games()
