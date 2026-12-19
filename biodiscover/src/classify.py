"""Fit lightweight image prototypes from cached features."""

from collections import defaultdict
from dataclasses import dataclass
import json

import numpy as np
from pandas import DataFrame

from .config import ProjectConfig
from .logging_utils import get_logger
from .schema import Prediction, is_noise_label, save_json
from .vision import adaption_text_vectors, image_encoder_id, load_image_vector, unit

LOG = get_logger(__name__)


@dataclass(frozen=True)
class ImageHead:
    """Class centroids in the shared CLIP feature space."""

    prototypes: dict[str, np.ndarray]

    def scores(self, embedding: np.ndarray) -> dict[str, float]:
        """Score one image against the known class centroids."""
        point = unit(embedding)
        return {label: float(vector @ point) for label, vector in self.prototypes.items()}


def load_image_head(config: ProjectConfig) -> ImageHead:
    """Load the persisted image head, including locally promoted classes."""
    path = config.paths.heads / "image_prototypes.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["encoder"] != image_encoder_id(config):
        raise ValueError("Stored image head was trained with a different encoder")
    return ImageHead({label: unit(np.asarray(vector)) for label, vector in payload["prototypes"].items()})


def fit_image_head(
    training: dict[str, list[np.ndarray]], text_vectors: dict[str, np.ndarray], blend_weight: float,
) -> ImageHead:
    """Blend text into existing image centroids without adding held-out labels."""
    prototypes = {}
    for label, images in sorted(training.items()):
        if not images:
            continue
        centroid = unit(np.stack([unit(vector) for vector in images]).mean(axis=0))
        text = text_vectors.get(label)
        if text is not None and blend_weight:
            centroid = unit((1 - blend_weight) * centroid + blend_weight * unit(text))
        prototypes[label] = centroid
    return ImageHead(prototypes)


def training_image_vectors(manifest: DataFrame, config: ProjectConfig) -> dict[str, list[np.ndarray]]:
    """Group real train image embeddings by class."""
    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    for row in manifest.to_dict("records"):
        label = row["label"]
        if (row["modality"] != "image" or row["split"] != "train" or not isinstance(label, str)
                or is_noise_label(label) or label in config.holdout_species
                or str(row["source_dataset"]).startswith(("fixture:", "stub_"))):
            continue
        vector = load_image_vector(row["id"], config)
        if vector is not None:
            grouped[label].append(vector)
    return dict(grouped)


def train_heads(manifest: DataFrame, config: ProjectConfig) -> None:
    """Train the image head and store both its encoder and prototype provenance."""
    training = training_image_vectors(manifest, config)
    if not training:
        raise ValueError("No real training image vectors. Run python -m src.vision first.")
    try:
        text = adaption_text_vectors(config, set(training))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        LOG.warning("Using the image-only head because text encoding failed (%s)", type(exc).__name__)
        text = {}
    head = fit_image_head(training, text, config.adaption.blend_weight)
    save_json(config.paths.heads / "image_prototypes.json", {
        "encoder": image_encoder_id(config), "text_blended_classes": sorted(text),
        "blend_weight": config.adaption.blend_weight,
        "prototypes": {label: vector.tolist() for label, vector in head.prototypes.items()},
    })


def predict_events(manifest: DataFrame, config: ProjectConfig) -> list[Prediction]:
    """Load heads and cached features to produce multimodal event decisions."""
    raise NotImplementedError("Implement full multimodal open-set event inference")
