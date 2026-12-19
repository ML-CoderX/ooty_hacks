"""Evaluation on labeled held-out observations."""

from typing import Any

from pandas import DataFrame

from .config import ProjectConfig
from .schema import ClusterRecord, Prediction


def evaluate_predictions(
    predictions: list[Prediction], clusters: list[ClusterRecord], manifest: DataFrame, config: ProjectConfig,
) -> dict[str, Any]:
    """Return measured performance and support counts for the final report."""
    raise NotImplementedError("Implement held-out evaluation and metrics")
