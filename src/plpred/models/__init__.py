from plpred.models.baselines import BaseRate, Bookmaker, EloLogit
from plpred.models.classifier import LGBMModel, LogisticModel
from plpred.models.dixon_coles import DixonColes
from plpred.models.draw import DrawRecalibrated, HierarchicalDraw
from plpred.models.ensemble import Ensemble

# Production mix is decided after each full backtest from the candidates below.
ENSEMBLE_CANDIDATES = ["logistic", "lightgbm", "dixon_coles", "hierarchical_draw", "draw_recalibrated"]
ENSEMBLE_COMPONENTS = ["logistic", "lightgbm", "dixon_coles"]

FACTORIES = {
    "base_rate": BaseRate,
    "elo_only": EloLogit,
    "bookmaker": Bookmaker,
    "logistic": LogisticModel,
    "logistic_no_odds": lambda: LogisticModel(use_odds=False),
    "lightgbm": LGBMModel,
    "lightgbm_no_odds": lambda: LGBMModel(use_odds=False),
    "dixon_coles": DixonColes,
    "hierarchical_draw": HierarchicalDraw,
    "draw_recalibrated": DrawRecalibrated,
}

__all__ = [
    "BaseRate", "Bookmaker", "EloLogit", "LGBMModel", "LogisticModel", "DixonColes",
    "HierarchicalDraw", "DrawRecalibrated", "Ensemble",
    "ENSEMBLE_COMPONENTS", "ENSEMBLE_CANDIDATES", "FACTORIES",
]
