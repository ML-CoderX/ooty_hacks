"""Quality-adaptive fusion of available audio and image evidence."""

from .config import ProjectConfig
from .schema import Modality, ModalityWeights, Quality


def fuse_modalities(
    scores: dict[Modality, dict[str, float]], quality: Quality, config: ProjectConfig,
) -> tuple[dict[str, float], ModalityWeights]:
    """Return fused species scores and normalized weights for available modalities."""
    raise NotImplementedError("Implement quality-adaptive modality fusion")
