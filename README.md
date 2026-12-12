# Premier League Predictor

[![Update predictions](https://github.com/papisho/premier-league-predictor/actions/workflows/update.yml/badge.svg)](https://github.com/papisho/premier-league-predictor/actions/workflows/update.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Tests](https://img.shields.io/badge/tests-15%20passing-brightgreen)

An end-to-end machine learning system that forecasts every Premier League match: win/draw/loss
probabilities, correct score, double chance, over/under 2.5 goals and both teams to score. It
retrains itself as results come in and publishes every prediction **before kickoff** to a public
log that is graded against the bookmakers.

- **Close to the betting market:** about 0.001 RPS behind bookmaker consensus over 2,790 held-out
  matches, and ahead of it in 2019-20 and 2023-24.
- **Production-style MLOps on a $0 budget:** a daily GitHub Actions pipeline ingests, grades,
  and publishes; retrain + next-gameweek predict run only after the open week is fully graded.
- **Honest evaluation:** walk-forward backtesting, a frozen public prediction log, and a promotion
  gate that blocks worse models.

**Live demo:** [premier-league-predict.streamlit.app](https://premier-league-predict.streamlit.app)

![PL Predictor demo](docs/pl_predictor_demo.gif)

## Results

Walk-forward backtest: each season is predicted by models trained only on earlier seasons.
Hyperparameters were tuned on 2016-18, so these 2019+ seasons are untouched test data. **RPS**
(Ranked Probability Score) is the standard metric for football forecasts; lower is better.

<!-- RESULTS:START -->
| Model | RPS | Log loss | Accuracy |
|---|---|---|---|
| Bookmaker consensus (benchmark) | 0.1985 | 0.970 | 54.2% |
| **Ensemble (this project)** | 0.1997 | 0.977 | 53.2% |
| Logistic regression | 0.1998 | 0.978 | 53.3% |
| LightGBM | 0.2012 | 0.983 | 53.2% |
| Dixon-Coles goals model | 0.2030 | 0.984 | 53.0% |
| Elo only | 0.2049 | 0.991 | 52.6% |
| Historical base rates | 0.2340 | 1.073 | 43.4% |

_2,790 matches, updated 2026-12-12._
<!-- RESULTS:END -->

![Model comparison](reports/figures/model_rps.png)

Secondary markets, all derived from a single scoreline probability grid:

<!-- MARKETS:START -->
| Market | Metric | Model | Benchmark |
|---|---|---|---|
| Over 2.5 goals | Brier | 0.2450 | 0.2411 (bookmaker) |
| Over 2.5 goals | Accuracy | 57.6% | 57.4% (bookmaker) |
| Both teams score | Brier | 0.2485 | 0.2491 (historical rate) |
| Correct score | Hit rate | 11.3% | 11.3% (always 1-1) |
<!-- MARKETS:END -->

## Progress over time

### During development

Each idea was kept only if it improved the walk-forward score. LightGBM was also tried; it scored
worse than logistic regression and ended up with almost no ensemble weight.

<!-- MILESTONES:START -->
| Version | Milestone | What changed | RPS | Gap to bookmakers |
|---|---|---|---|---|
| v0 | Historical base rates | Always predict the long-run H/D/A frequencies | 0.2340 | +0.0355 |
| v1 | Elo ratings | Own Elo with margin of victory, season regression, promoted-team priors | 0.2049 | +0.0064 |
| v2 | + rolling form | Logistic regression on Elo + 5/10-game form, shots, rest days | 0.2031 | +0.0046 |
| v3 | + market odds | Bookmaker implied probabilities as features | 0.1998 | +0.0013 |
| v4 | Dixon-Coles (standalone) | Scoreline grid: unlocks correct score, O/U, BTTS | 0.2030 | +0.0045 |
| v5 | Ensemble | Logistic + LightGBM + Dixon-Coles, weights from earlier seasons only | 0.1997 | +0.0012 |
<!-- MILESTONES:END -->

![Development progress](reports/figures/progress_milestones.png)

### Since going live

<!-- LIVE:START -->
**10 graded predictions**, all published before kickoff. Model RPS 0.2315 vs bookmakers 0.2319 (0.0004 ahead of the market); accuracy 20.0% vs 20.0%.

![Live track record](reports/figures/live_track_record.png)
<!-- LIVE:END -->

### Model versions

Every retraining run is recorded, including candidates the promotion gate rejected.

<!-- VERSIONS:START -->
2 training runs so far, 2 promoted. Full history: [`reports/model_history.csv`](reports/model_history.csv).
<!-- VERSIONS:END -->

## What this project demonstrates

- **Leak-free feature engineering:** every feature uses only matches finished before kickoff, and
  tests check this by altering a result and asserting earlier features don't change.
- **Probabilistic modelling:** multinomial logistic regression, gradient boosting with temperature
  calibration, and a Dixon-Coles bivariate Poisson goals model fitted with an analytic gradient.
- **Rigorous evaluation:** walk-forward splits, proper scoring rules (RPS, log loss, Brier),
  calibration curves, and strong baselines including the betting market.
- **MLOps:** scheduled retraining, a model registry, an out-of-sample promotion gate,
  immutable prediction logging, and automated grading.
- **Data engineering:** five data sources with different team spellings, malformed historical CSVs,
  and sources that go down without warning, all handled without breaking the pipeline.
- **Product:** a public website showing predictions, a matchweek strength strip, league news,
  a track record and progress.

## Engineering notes

- **A feature-sparsity bug caught in production.** xG only exists for the current season, so it
  was imputed for 98% of training rows. The few real values then looked like 10-24 sigma outliers,
  and the first live predictions made Tottenham favourites against Arsenal. Features now need at
  least 50% coverage in the training data before a model may use them, and a regression test
  covers it.
- **Simple beat complex.** On about 9,000 noisy matches, L2-regularised logistic regression beat a
  tuned LightGBM. The ensemble weights reflect that instead of forcing a fancier model.
- **One grid for every market.** The Dixon-Coles scoreline grid is rescaled so its home, draw and
  away regions match the ensemble's probabilities. Correct score, over/under and BTTS are
  therefore always consistent with the headline pick.
- **Sources fail.** Understat, ClubElo and FBref were all unreachable while this was built. Elo is
  computed in-house, and optional sources degrade gracefully and switch back on automatically.

## How it works

```mermaid
flowchart LR
    sources["football-data.co.uk, FPL, Understat, ClubElo"] --> ingest["Ingest to DuckDB"]
    ingest --> features["Leak-free features: Elo, rolling form, odds"]
    features --> logistic["Logistic regression"]
    features --> lgbm["LightGBM"]
    ingest --> dc["Dixon-Coles goals model"]
    logistic --> ensemble["Weighted ensemble"]
    lgbm --> ensemble
    dc --> ensemble
    dc --> grid["Scoreline grid"]
    ensemble --> grid
    grid --> markets["W/D/L, correct score, double chance, O/U 2.5, BTTS"]
    markets --> logFile["Frozen prediction log"]
    logFile --> site["Streamlit site"]
```

The daily pipeline:

```mermaid
flowchart TD
    fetch["Fetch results, fixtures, odds, injuries"] --> grade["Grade frozen predictions"]
    grade --> week{"Open gameweek fully finished + graded?"}
    week -->|no| predict["Predict remaining open-GW fixtures"]
    week -->|yes| retrain["Retrain on new results"]
    retrain --> gate{"Out-of-sample RPS no worse than live record?"}
    gate -->|yes| promote["Promote to private model store"]
    gate -->|no| keep["Keep live model"]
    promote --> predict
    keep --> predict
    predict --> publish["Publish log, reports, README tables"]
```

## Data sources

| Source | Used for |
|---|---|
| [football-data.co.uk](https://www.football-data.co.uk/englandm.php) | Results, match stats and odds since 2000-01, current-season xG, weekly fixtures |
| [Fantasy Premier League API](https://fantasy.premierleague.com/api/bootstrap-static/) | Fixture fallback, injuries and suspensions (snapshotted every run) |
| [xGTables](https://www.xgtables.io/understat-data/) (Understat CSVs) | Historical match xG 2017–2025; free |
| [football-data.org](https://www.football-data.org) | Fixture/result backup (free API token) |
| [ClubElo](http://clubelo.com) | Cross-check for the in-house Elo; optional |
| [Premier League news](https://www.premierleague.com/en/news/) (attempted) / [BBC Sport PL RSS](https://feeds.bbci.co.uk/sport/football/premier-league/rss.xml) | Site headlines only (title, summary, link, image); cached to `site/news.json` in the daily pipeline. Full articles stay on the source sites. |

## Tech stack

Python, pandas, NumPy, SciPy, scikit-learn, LightGBM, DuckDB, Matplotlib, Plotly, Streamlit,
pytest, GitHub Actions.

## Repository layout

```
src/plpred/
  ingest/          one module per data source
  features/        Elo, rolling form, odds
  models/          baselines, logistic, LightGBM, Dixon-Coles, ensemble
  evaluate/        metrics, walk-forward backtest, markets backtest
  markets.py       scoreline grid to every market
  pipeline.py      grade, retrain with gate, predict, publish
  progress.py      progress history, charts, README tables
app/               Streamlit site
notebooks/         EDA and model evaluation, with outputs
reports/           backtest tables, progress history, figures
data/predictions/  frozen public prediction log
```

The trained model, full registry and ensemble weights live in a separate private repository that
only the pipeline can reach. This repository has everything needed to review the approach and
verify the results.

## Running locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .

plpred update --full-backtest     # trains a fresh local model (about 3 minutes)
streamlit run app/streamlit_app.py
pytest
```

## Roadmap

- [x] Data ingestion and storage (26 seasons, 10,000+ matches)
- [x] Baselines and exploratory analysis
- [x] Win/draw/loss models with walk-forward backtest
- [x] Dixon-Coles goals model and ensemble
- [x] Daily automated pipeline with promotion gate
- [x] Website
- [x] Correct score, double chance, over/under, BTTS
- [ ] Public deployment (Streamlit Cloud)
- [x] Historical xG **data** backfilled (2017–2025); not yet in production features (no RPS gain)
- [x] Draw-model experiments (hierarchical / recalibrated); no RPS gain vs logistic yet
- [x] Closing-line benchmark + lagged movement experiment (movement not used in production)
- [ ] Injury feature from accumulated FPL snapshots (~4–8 weeks)
- [ ] Revisit xG / draw modelling when more evidence appears

## Author

Built by [@papisho](https://github.com/papisho). Arsenal fan.

Copyright (c) 2026. All rights reserved. The source is published for review; no license is granted
for reuse.
