# Injury / availability feature (deferred)

FPL player snapshots are already saved on every ingest under `data/raw/fpl_snapshots/`.
The website shows key absences, but they are **not** model features yet.

## Why wait

A single snapshot only describes the current squad status. Training a model on it would
leak the present into the past. We need a history of pre-match snapshots so each
training row can use the availability that was known *before that kickoff*.

## When to build it

After about 4–8 weeks of daily snapshots (roughly one month of matchweeks):

1. Index snapshots by `snapshot_at`.
2. For each historical match, take the latest snapshot strictly before kickoff.
3. Engineer `absent_share_points` for home and away (already computed for the site in
   `plpred.availability.key_absences`).
4. Add the columns through the feature coverage gate and re-run the walk-forward backtest.
5. Keep them only if RPS improves.

Until then, keep collecting snapshots and showing absences on the Streamlit site.
