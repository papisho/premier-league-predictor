import pandas as pd
import pytest

from plpred import progress


def _summary():
    return pd.DataFrame([
        {"model": m, "n": 100, "rps": r, "log_loss": 1.0, "brier": 0.6, "accuracy": 0.5}
        for m, r in [("bookmaker", 0.198), ("ensemble", 0.199), ("logistic", 0.2), ("elo_only", 0.205),
                     ("base_rate", 0.234), ("dixon_coles", 0.203), ("logistic_no_odds", 0.203)]
    ])


def test_readme_blocks_are_replaced_idempotently(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\noutro\n", encoding="utf-8")
    monkeypatch.setattr(progress, "README", readme)
    monkeypatch.setattr(progress, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(progress, "FIG_DIR", tmp_path)
    summary = _summary()
    ms = progress.milestones(summary)
    log = pd.DataFrame(columns=["result", "kickoff"])
    progress.update_readme(summary, ms, pd.DataFrame(), log)
    once = readme.read_text(encoding="utf-8")
    progress.update_readme(summary, ms, pd.DataFrame(), log)
    assert readme.read_text(encoding="utf-8") == once
    assert "old" not in once and once.startswith("intro") and once.rstrip().endswith("outro")
    assert "0.1990" in once


def test_milestones_report_gap_to_bookmaker():
    ms = progress.milestones(_summary()).set_index("version")
    assert ms.loc["v5", "gap_to_bookmaker"] == pytest.approx(0.001)
    assert list(ms.index) == ["v0", "v1", "v2", "v3", "v4", "v5"]
