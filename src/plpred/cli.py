"""Command line entry point: `plpred <command>` (or `python -m plpred <command>`)."""
from __future__ import annotations

import argparse
import json
import logging
import warnings

import pandas as pd


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="plpred", description="Premier League match predictor")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="download all sources into DuckDB")
    sub.add_parser("features", help="rebuild the feature table")
    sub.add_parser("backtest", help="walk-forward backtest of every model; writes reports/")
    sub.add_parser("miss-report", help="what the misses have in common; writes reports/miss_patterns.csv")
    sub.add_parser("feature-gate", help="walk-forward test of the surprise features; writes reports/feature_gate.csv")
    sub.add_parser("retrain", help="train a candidate and promote it if it passes the gate")
    sub.add_parser("train-candidate", help="train improved ensemble to candidate.joblib without replacing live")
    sub.add_parser("promote-candidate", help="promote candidate.joblib to live (after weekend grading)")
    sub.add_parser("predict", help="predict upcoming fixtures into the prediction log")
    sub.add_parser("grade", help="attach results to past predictions")
    sub.add_parser("publish", help="write site/*.json")
    up = sub.add_parser("update", help="ingest, features, grade, retrain, predict, publish")
    up.add_argument("--full-backtest", action="store_true", help="also re-run the backtest and refresh ensemble weights")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    warnings.filterwarnings("ignore", category=UserWarning)
    from plpred import features, ingest, pipeline

    pd.set_option("display.width", 160)
    if args.command == "ingest":
        print(ingest.run())
    elif args.command == "features":
        print(features.run().shape)
    elif args.command == "backtest":
        print(pipeline.run_backtest().round(4).to_string(index=False))
    elif args.command == "miss-report":
        print(pipeline.write_miss_report().round(3).to_string(index=False))
    elif args.command == "feature-gate":
        print(pipeline.feature_gate().round(5).to_string(index=False))
    elif args.command == "retrain":
        print(json.dumps(pipeline.retrain(), indent=2))
    elif args.command == "train-candidate":
        print(json.dumps(pipeline.train_candidate(), indent=2))
    elif args.command == "promote-candidate":
        print(json.dumps(pipeline.promote_candidate(), indent=2))
    elif args.command == "predict":
        fresh = pipeline.predict_upcoming()
        cols = ["kickoff", "home", "away", "p_h", "p_d", "p_a", "pick", "top_score"]
        print(fresh[cols].round(3).to_string(index=False) if not fresh.empty else "no upcoming fixtures")
    elif args.command == "grade":
        pipeline.grade()
        print(json.dumps(pipeline.track_record(), indent=2))
    elif args.command == "publish":
        pipeline.publish()
    elif args.command == "update":
        print(json.dumps(pipeline.update(args.full_backtest), indent=2, default=str))


if __name__ == "__main__":
    main()
