"""Online class growth from human-reviewed clusters."""

from collections.abc import Sequence

from .config import ProjectConfig
from .schema import ClusterRecord


def promote_cluster(
    cluster: ClusterRecord, species: str, reviewed_event_ids: Sequence[str], config: ProjectConfig,
) -> None:
    """Refit lightweight heads and novelty statistics using reviewed cached examples."""
    raise NotImplementedError("Implement class promotion using cached embeddings")
