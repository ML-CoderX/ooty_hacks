"""Frozen audio embeddings and temporal foreground evidence."""

from pandas import DataFrame

from .config import ProjectConfig


def embed_audio(manifest: DataFrame, config: ProjectConfig) -> None:
    """Cache audio window vectors and quality metadata for manifest audio rows."""
    raise NotImplementedError("Implement frozen audio embedding and caching")
