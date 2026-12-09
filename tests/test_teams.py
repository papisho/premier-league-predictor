"""Canonical team-name mapping across data sources."""
from __future__ import annotations

from plpred.teams import canonical


def test_afc_suffix_maps_to_football_data_names():
    assert canonical("Sunderland AFC") == "Sunderland"
    assert canonical("Hull City AFC") == "Hull"
    assert canonical("Hull City") == "Hull"


def test_fc_suffix_still_stripped():
    assert canonical("Arsenal FC") == "Arsenal"
    assert canonical("Manchester United FC") == "Man United"


def test_afc_bournemouth_prefix_kept():
    assert canonical("AFC Bournemouth") == "Bournemouth"


def test_already_canonical_unchanged():
    assert canonical("Sunderland") == "Sunderland"
    assert canonical("Hull") == "Hull"
    assert canonical("Nott'm Forest") == "Nott'm Forest"
