"""Frozen image embeddings and detections."""

from pandas import DataFrame

from .config import ProjectConfig


def embed_images(manifest: DataFrame, config: ProjectConfig) -> None:
    """Cache image vectors and quality metadata for manifest image rows."""
    raise NotImplementedError("Implement frozen image embedding and caching")
