"""Per-class novelty calibration based on held-out validation examples."""

from collections.abc import Sequence

from .config import ProjectConfig


def fit_thresholds(distances: dict[str, Sequence[float]], config: ProjectConfig) -> dict[str, float]:
    """Estimate class-specific novelty thresholds from validation distances."""
    raise NotImplementedError("Implement per-class validation thresholds")


def novelty_score(species: str, distance: float, thresholds: dict[str, float]) -> float:
    """Return a normalized novelty score based on the class threshold."""
    raise NotImplementedError("Implement the adaptive open-set score")
