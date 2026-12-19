"""Lightweight classification from cached modality embeddings."""

from pandas import DataFrame

from .config import ProjectConfig
from .schema import Prediction


def train_heads(manifest: DataFrame, config: ProjectConfig) -> None:
    """Fit heads using train rows and cache the learned parameters."""
    raise NotImplementedError("Implement lightweight head training")


def predict_events(manifest: DataFrame, config: ProjectConfig) -> list[Prediction]:
    """Load the heads and cached features to produce preliminary event decisions."""
    raise NotImplementedError("Implement open-set event inference")
