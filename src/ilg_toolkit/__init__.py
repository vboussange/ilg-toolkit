"""ILG Toolkit: inverse landscape genetics (ILG) in JAX."""

from .calibration import (
    AbstractCalibrationHead,
    DirectCalibrationHead,
    fit_calibration_head,
    MLPECalibrationHead,
)
from .config import TrainingConfig
from .data import PairwiseObservations, RegionBatch, TargetSpec
from .ensemble import Ensemble, EnsemblePrediction
from .losses import AbstractLoss, Log1pLoss, MLPELoss
from .metrics import compute_conductance_stability, compute_embedding_stability
from .model import LandscapeGeneticsModel
from .penalties import RidgePenalty
from .persistence import ArtifactError, load_model, save_model
from .prediction import Prediction
from .training import StepRecord, train, TrainingState


__all__ = [
    "AbstractCalibrationHead",
    "AbstractLoss",
    "ArtifactError",
    "DirectCalibrationHead",
    "Ensemble",
    "EnsemblePrediction",
    "LandscapeGeneticsModel",
    "Log1pLoss",
    "MLPECalibrationHead",
    "MLPELoss",
    "PairwiseObservations",
    "Prediction",
    "RegionBatch",
    "RidgePenalty",
    "StepRecord",
    "TargetSpec",
    "TrainingConfig",
    "TrainingState",
    "compute_conductance_stability",
    "compute_embedding_stability",
    "fit_calibration_head",
    "load_model",
    "save_model",
    "train",
]
