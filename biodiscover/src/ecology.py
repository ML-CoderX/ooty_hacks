"""Ecological context and observation plausibility."""

from collections.abc import Sequence

from .schema import ManifestRow


def ecological_plausibility(
    species: str | None, event: Sequence[ManifestRow], references: Sequence[ManifestRow],
) -> float:
    """Return a plausibility score using the available ecological metadata."""
    raise NotImplementedError("Implement ecological context scoring")
