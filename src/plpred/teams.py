"""Canonical team names.

football-data.co.uk spellings are canonical. Every other source maps onto them here,
so joins across sources never silently drop matches.
"""
from __future__ import annotations

ALIASES: dict[str, str] = {
    # Fantasy Premier League
    "Man Utd": "Man United",
    "Spurs": "Tottenham",
    # Understat / long-form names
    "Manchester United": "Man United",
    "Manchester City": "Man City",
    "Newcastle United": "Newcastle",
    "Tottenham Hotspur": "Tottenham",
    "West Ham United": "West Ham",
    "Wolverhampton Wanderers": "Wolves",
    "Nottingham Forest": "Nott'm Forest",
    "Brighton & Hove Albion": "Brighton",
    "Brighton and Hove Albion": "Brighton",
    "Leicester City": "Leicester",
    "Leeds United": "Leeds",
    "West Bromwich Albion": "West Brom",
    "Queens Park Rangers": "QPR",
    "Luton Town": "Luton",
    "Ipswich Town": "Ipswich",
    "Norwich City": "Norwich",
    "Cardiff City": "Cardiff",
    "Swansea City": "Swansea",
    "Huddersfield Town": "Huddersfield",
    "Hull City": "Hull",
    "Stoke City": "Stoke",
    "Coventry City": "Coventry",
    "Sheffield Utd": "Sheffield United",
    "AFC Bournemouth": "Bournemouth",
}


def canonical(name: str) -> str:
    name = name.strip()
    return ALIASES.get(name, name)
