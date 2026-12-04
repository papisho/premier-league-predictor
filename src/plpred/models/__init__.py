from plpred.models.baselines import BaseRate, Bookmaker, EloLogit
from plpred.models.classifier import LGBMModel, LogisticModel
from plpred.models.dixon_coles import DixonColes
from plpred.models.ensemble import Ensemble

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
}

__all__ = [
    "BaseRate", "Bookmaker", "EloLogit", "LGBMModel", "LogisticModel", "DixonColes",
    "Ensemble", "ENSEMBLE_COMPONENTS", "FACTORIES",
]
