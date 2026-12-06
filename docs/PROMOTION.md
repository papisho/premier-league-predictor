# Candidate promotion (plan C)

Live model: `models_store/current.joblib`  
Candidate: `models_store/candidate.joblib`

## Rules

1. This weekend’s locked predictions in `data/predictions/log.csv` must be graded first.
   The daily Actions job enforces that automatically: it retrains only after the open
   gameweek is fully provisional FT + graded.
2. Promote only if `reports/improvement_comparison.csv` shows the new ensemble **better**
   (lower RPS) than the baseline on 2019+ walk-forward.
3. Then run:

```powershell
plpred promote-candidate
plpred predict
plpred publish
```

If the candidate is not better, do **not** promote. Keep collecting data (xG, FPL
snapshots, football-data.org) and try again later.

## What the improvement pass found (2026-12-04)

| Change | Result |
|---|---|
| Historical xG backfill (xGTables 2017–2025) | Data quality win; **did not** improve W/D/L RPS in production features |
| Lagged odds movement | **Did not** improve RPS; left out of production features |
| Hierarchical / recalibrated draw models | Competitive with logistic (~0.2002) but **did not** beat it |
| Closing-line benchmark | Closing RPS 0.1972 vs opening 0.1985 (tougher bar); used as benchmark only |
| football-data.org API | Wired as fixture backup behind `FOOTBALL_DATA_ORG_TOKEN` |

Production features therefore stay on the previous winning set. Infrastructure for the
failed experiments remains in the repo so we can revisit them.
