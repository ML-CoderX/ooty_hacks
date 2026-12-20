"""Load the reproducible project settings as typed models."""

from __future__ import annotations

from functools import lru_cache
import os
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
    model_directory: Path | None = None
    manifest_file: Path | None = None

    @property
    def manifest(self) -> Path:
        """Return the canonical manifest path."""
        return self.manifest_file or self.data / "manifest.parquet"

    @property
    def embeddings(self) -> Path:
        """Return the root of model-specific caches."""
        return self.cache / "embeddings"

    @property
    def heads(self) -> Path:
        """Return the lightweight classifier artifact directory."""
        return self.cache / "heads"

    @property
    def models(self) -> Path:
        """Return the calibrated species and open-set artifact directory."""
        return self.model_directory or self.cache / "models"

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
    conflict_conf: Probability = 0.75
    cluster_min_size: Annotated[int, Field(ge=2)]


class AudioSettings(Contract):
    """Audio input and preprocessing configuration."""

    input_sample_rate_hz: PositiveInt
    model_sample_rate_hz: PositiveInt
    window_seconds: PositiveFloat
    hop_seconds: PositiveFloat
    batch_size: PositiveInt = 8
    panns_checkpoint: Path | None = None
    ast_checkpoint: str = "MIT/ast-finetuned-audioset-10-10-0.4593"
    fallback_to_ast: bool = True
    snr_floor_db: float = 5
    noise_flatness_min: Probability = 0.40
    noise_low_frequency_min: Probability = 0.12
    noise_low_frequency_hz: PositiveInt = 1200
    silence_rms: PositiveFloat = 0.002
    noise_floor_percentile: Annotated[float, Field(gt=0, lt=50)] = 20
    noise_floor_seconds: PositiveFloat = 0.8
    species_overlap_probability: Probability = 0.60
    overlap_tolerance_seconds: PositiveFloat = 0.08
    overlap_bands_hz: list[tuple[PositiveFloat, PositiveFloat]] = Field(
        default_factory=lambda: [(180, 1200), (1200, 3500), (3500, 10000)], min_length=2,
    )

    @model_validator(mode="after")
    def check_hop(self) -> AudioSettings:
        """Keep adjoining audio windows contiguous or overlapping."""
        if self.hop_seconds > self.window_seconds:
            raise ValueError("hop_seconds must not exceed window_seconds")
        if self.model_sample_rate_hz != 32000:
            raise ValueError("Audio windows must be sampled at 32 kHz")
        if any(lo >= hi or hi > self.model_sample_rate_hz / 2 for lo, hi in self.overlap_bands_hz):
            raise ValueError("Overlap bands must be ordered and within Nyquist")
        if any(first[1] > second[0] for first, second in zip(self.overlap_bands_hz, self.overlap_bands_hz[1:])):
            raise ValueError("Overlap bands must be disjoint and in ascending order")
        return self


class VisionSettings(Contract):
    """Image preprocessing configuration."""

    image_size_px: PositiveInt
    batch_size: PositiveInt = 16
    checkpoint: Path | None = None
    edge_threshold: Probability = 0.04
    low_texture_density: Probability = 0.12
    occlusion_embedding_weight: Probability = 0.35
    empty_prompt_weight: Probability = 0.50
    empty_threshold: Probability = 0.65
    tile_probability: Probability = 0.70
    tile_logit_scale: PositiveFloat = 20


class ClassificationSettings(Contract):
    """Species head, preprocessing and recording pooling controls."""

    pca_dims: Annotated[int, Field(ge=0)] = 128
    c: PositiveFloat = 1.0
    use_mlp: bool = False
    mlp_hidden_units: PositiveInt = 64
    audio_max_weight: Probability = 0.5
    ece_bins: PositiveInt = 10


class NoveltySettings(Contract):
    """Embedding distances, ensemble weights and ambiguity controls."""

    pca_dims: PositiveInt = 128
    k: PositiveInt = 10
    weights: tuple[Probability, Probability, Probability] = (0.40, 0.40, 0.20)
    borderline_margin: Probability = 0.05
    probability_margin: Probability = 0.10

    @model_validator(mode="after")
    def check_weights(self) -> NoveltySettings:
        """Require at least one active score."""
        if sum(self.weights) == 0:
            raise ValueError("At least one novelty weight must be positive")
        return self


class ModalityDropout(Contract):
    """Per-modality dropout probabilities for future training."""

    audio: Probability
    image: Probability

    @model_validator(mode="after")
    def exclusive(self) -> ModalityDropout:
        """Keep the two mutually exclusive drop arms within one probability mass."""
        if self.audio + self.image > 1:
            raise ValueError("Audio and image dropout probabilities must sum to at most one")
        return self


class ClusteringSettings(Contract):
    """Event geometry, contrastive projection and artifact detection."""

    pca_dims: PositiveInt = 64
    n_neighbors: Annotated[int, Field(ge=2)] = 15
    min_dist: Probability = 0.10
    use_ssl_projection: bool = False
    ssl_epochs: PositiveInt = 5
    artifact_fraction: Annotated[float, Field(gt=0.5, le=1)] = 0.80


class AdaptationSettings(Contract):
    """Limits for event-level replay and the promotion validation split."""

    replay_per_class: Annotated[int, Field(ge=2)] = 40
    validation_fraction: Annotated[float, Field(gt=0, lt=0.5)] = 0.25


class FusionSettings(Contract):
    """Validation support, fallback controls, and ambiguity penalties."""

    min_validation: PositiveInt = 12
    max_augmented_per_modality: PositiveInt = 30
    audio_fallback: Probability = 0.70
    image_fallback: Probability = 0.70
    fallback_quality_weight: Probability = 0.75
    conflict_penalty: Probability = 0.20
    novelty_veto_relative_reliability: Probability = 0.65


class EcologySettings(Contract):
    """Strength of the soft prior and review thresholds."""

    floor: Annotated[float, Field(gt=0, le=1)] = 0.35
    alpha: Annotated[float, Field(ge=0)] = 0.55
    altitude_scale_m: PositiveFloat = 350
    surprise_thresh: Probability = 0.35
    novelty_rate_threshold: Probability = 0.25
    min_site_observations: PositiveInt = 5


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
    target_tpr: Annotated[float, Field(gt=0, le=1)] = 0.95
    classification: ClassificationSettings = Field(default_factory=ClassificationSettings)
    novelty: NoveltySettings = Field(default_factory=NoveltySettings)
    clustering: ClusteringSettings = Field(default_factory=ClusteringSettings)
    adaptation: AdaptationSettings = Field(default_factory=AdaptationSettings)
    fusion: FusionSettings = Field(default_factory=FusionSettings)
    ecology: EcologySettings = Field(default_factory=EcologySettings)
    adaption: AdaptionSettings = Field(default_factory=AdaptionSettings)


@lru_cache(maxsize=1)
def get_config() -> ProjectConfig:
    """Read the selected YAML once and resolve paths from the project root."""
    path = ROOT / os.environ.get("BIODISCOVER_CONFIG", "config.yaml")
    config = ProjectConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    resolved = {name: (ROOT / value).resolve() for name, value in config.paths if value is not None}
    return config.model_copy(update={"paths": Paths(**resolved)})
