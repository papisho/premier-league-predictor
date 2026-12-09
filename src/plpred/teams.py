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
    "Hull City AFC": "Hull",
    "Sunderland AFC": "Sunderland",
    "Stoke City": "Stoke",
    "Coventry City": "Coventry",
    "AFC Bournemouth": "Bournemouth",
    "Birmingham City": "Birmingham",
    "Blackburn Rovers": "Blackburn",
    "Bolton Wanderers": "Bolton",
    "Charlton Athletic": "Charlton",
    "Wigan Athletic": "Wigan",
    # football-data.org often appends FC / AFC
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
    "Sunderland AFC": "Sunderland",
    "Hull City AFC": "Hull",
}


def canonical(name: str) -> str:
    """Map any source spelling onto the football-data.co.uk team name."""
    name = (name or "").strip()
    if not name:
        return name
    if name in ALIASES:
        return ALIASES[name]
    # football-data.org: "Sunderland AFC", "Arsenal FC" — strip suffix then alias again.
    # Keep leading "AFC Bournemouth" via ALIASES above (do not strip a leading AFC).
    for suffix in (" FC", " AFC"):
        if name.endswith(suffix):
            stem = name[: -len(suffix)].strip()
            return ALIASES.get(stem, stem)
    return name
