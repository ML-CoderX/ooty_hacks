"""Load the reproducible project settings as typed models."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from .schema import Contract, Nonempty, Probability

ROOT = Path(__file__).resolve().parents[1]


class Paths(Contract):
    """Root directories for data and stage artifacts."""

    data: Path
    cache: Path
    outputs: Path

    @property
    def manifest(self) -> Path:
        """Return the canonical manifest path."""
        return self.data / "manifest.parquet"

    @property
    def embeddings(self) -> Path:
        """Return the root of model-specific caches."""
        return self.cache / "embeddings"

    @property
    def heads(self) -> Path:
        """Return the lightweight classifier artifact directory."""
        return self.cache / "heads"

    @property
    def figures(self) -> Path:
        """Return the evaluation figures directory."""
        return self.outputs / "figures"


class Models(Contract):
    """Configured embedding models and lightweight classifier."""

    audio: Nonempty
    vision: Nonempty
    classifier: Nonempty


class Thresholds(Contract):
    """Default controls for recognition, novelty calibration, and clustering."""

    known_probability: Probability
    biological_signal: Probability
    novelty_quantile: Probability
    conflict_margin: Probability
    cluster_min_size: Annotated[int, Field(ge=2)]


class AudioSettings(Contract):
    """Audio input and preprocessing configuration."""

    input_sample_rate_hz: PositiveInt
    model_sample_rate_hz: PositiveInt
    window_seconds: PositiveFloat
    hop_seconds: PositiveFloat

    @model_validator(mode="after")
    def check_hop(self) -> AudioSettings:
        """Keep adjoining audio windows contiguous or overlapping."""
        if self.hop_seconds > self.window_seconds:
            raise ValueError("hop_seconds must not exceed window_seconds")
        return self


class VisionSettings(Contract):
    """Image preprocessing configuration."""

    image_size_px: PositiveInt


class ModalityDropout(Contract):
    """Per-modality dropout probabilities for future training."""

    audio: Probability
    image: Probability


class AdaptionSettings(Contract):
    """Budget and feature controls for the optional-at-runtime sponsor stage."""

    enabled: bool = True
    max_credits: Annotated[float, Field(ge=0)] = 1.0
    pilot_rows: Annotated[int, Field(ge=1, le=30)] = 30
    use_cached_fallback: bool = True
    blend_weight: Probability = 0.15
    timeout_seconds: PositiveFloat = 300
    poll_seconds: PositiveFloat = 3


class ProjectConfig(Contract):
    """Typed project configuration shared by all stages."""

    seed: Annotated[int, Field(ge=0)]
    paths: Paths
    models: Models
    thresholds: Thresholds
    audio: AudioSettings
    vision: VisionSettings
    modality_dropout: ModalityDropout
    holdout_species: list[Nonempty] = Field(default_factory=list)
    adaption: AdaptionSettings = Field(default_factory=AdaptionSettings)


@lru_cache(maxsize=1)
def get_config() -> ProjectConfig:
    """Read config.yaml once, resolving configured paths from the project root."""
    path = ROOT / "config.yaml"
    config = ProjectConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    resolved = {name: (ROOT / value).resolve() for name, value in config.paths}
    return config.model_copy(update={"paths": Paths(**resolved)})
