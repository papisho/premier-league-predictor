"""Canonical team names.

football-data.co.uk spellings are canonical. Every other source maps onto them here,
so joins across sources never silently drop matches.
"""
from __future__ import annotations

ALIASES: dict[str, str] = {
    # Fantasy Premier League / short forms
    "Man Utd": "Man United",
    "Spurs": "Tottenham",
    "Sheffield Utd": "Sheffield United",
    # Understat / xGTables / long-form names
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
    "AFC Bournemouth": "Bournemouth",
    "Birmingham City": "Birmingham",
    "Blackburn Rovers": "Blackburn",
    "Bolton Wanderers": "Bolton",
    "Charlton Athletic": "Charlton",
    "Wigan Athletic": "Wigan",
    # football-data.org often appends FC
    "Arsenal FC": "Arsenal",
    "Chelsea FC": "Chelsea",
    "Liverpool FC": "Liverpool",
    "Everton FC": "Everton",
    "Fulham FC": "Fulham",
    "Southampton FC": "Southampton",
    "Watford FC": "Watford",
    "Burnley FC": "Burnley",
    "Brentford FC": "Brentford",
    "Brighton & Hove Albion FC": "Brighton",
    "Manchester United FC": "Man United",
    "Manchester City FC": "Man City",
    "Newcastle United FC": "Newcastle",
    "Tottenham Hotspur FC": "Tottenham",
    "West Ham United FC": "West Ham",
    "Wolverhampton Wanderers FC": "Wolves",
    "Nottingham Forest FC": "Nott'm Forest",
    "Aston Villa FC": "Aston Villa",
    "Crystal Palace FC": "Crystal Palace",
    "Leicester City FC": "Leicester",
    "Leeds United FC": "Leeds",
    "Ipswich Town FC": "Ipswich",
    "AFC Bournemouth": "Bournemouth",
}


def canonical(name: str) -> str:
    name = name.strip()
    if name.endswith(" FC") and name not in ALIASES:
        stem = name[:-3]
        return ALIASES.get(stem, stem)
    return ALIASES.get(name, name)
