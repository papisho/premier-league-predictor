"""Persist the learned Risk model beside the match ensemble."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib

from plpred.config import MODELS_DIR
from plpred.risk import RiskModel

RISK_FILE = MODELS_DIR / "risk.joblib"
META_FILE = MODELS_DIR / "risk_meta.json"


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load() -> dict | None:
    """``model``, ``probe``, and metadata; None when no artifact exists."""
    if not RISK_FILE.exists():
        return None
    return joblib.load(RISK_FILE)


def save(model: RiskModel, probe: RiskModel, *, meta: dict | None = None) -> str:
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    payload = {"version": version, "model": model, "probe": probe, **(meta or {})}
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, RISK_FILE)
    META_FILE.write_text(json.dumps({k: v for k, v in payload.items() if k not in ("model", "probe")}, indent=2, default=str))
    return version


def current_version() -> str | None:
    art = load()
    return art.get("version") if art else None