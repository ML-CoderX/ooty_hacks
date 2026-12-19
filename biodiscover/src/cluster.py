"""Candidate discovery from novel biological observations."""

from pandas import DataFrame

from .config import ProjectConfig
from .schema import ClusterRecord, Prediction


def cluster_events(
    predictions: list[Prediction], manifest: DataFrame, config: ProjectConfig,
) -> tuple[list[Prediction], list[ClusterRecord]]:
    """Return predictions with cluster links and the candidate cluster records."""
    raise NotImplementedError("Implement novel observation clustering")
