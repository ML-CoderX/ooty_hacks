"""Train and calibrate known-species heads on cached image and audio features."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import json
from pathlib import Path
from uuid import uuid4
from typing import TYPE_CHECKING

import joblib
import numpy as np
import pandas as pd
from pandas import DataFrame
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelBinarizer, normalize

from .config import ProjectConfig, get_config
from .logging_utils import get_logger
from .schema import Modality, Prediction, atomic_write, is_noise_label, save_json, validate_manifest
from .vision import adaption_text_vectors, image_encoder_id, image_truth, load_image_vector, unit

LOG = get_logger(__name__)
MODALITIES: tuple[Modality, ...] = ("audio", "image")

if TYPE_CHECKING:
    from .novelty import OpenSetGate


@dataclass
class MediaEmbeddings:
    """Cached vectors grouped by recording or image ID, and upstream noise decisions."""

    vectors: dict[str, np.ndarray]
    noise_ids: set[str]
    encoder: str
    noise_source: str
    biological_fractions: dict[str, float] = field(default_factory=dict)

    def subset(self, ids: Sequence[str]) -> MediaEmbeddings:
        """Restrict a cache view to the given IDs without copying feature arrays."""
        return MediaEmbeddings({record_id: self.vectors[record_id] for record_id in ids if record_id in self.vectors},
                               self.noise_ids.intersection(ids), self.encoder, self.noise_source,
                               {record_id: self.biological_fractions[record_id] for record_id in ids
                                if record_id in self.biological_fractions})


def species_rows(manifest: DataFrame, modality: Modality, split: str) -> DataFrame:
    """Select labeled biological examples for one split and modality."""
    rows = manifest.loc[(manifest["modality"] == modality) & (manifest["split"] == split)]
    return rows.loc[rows["label"].map(lambda label: isinstance(label, str) and image_truth(label) == 1)]


def load_embeddings(
    modality: Modality, manifest: DataFrame, config: ProjectConfig, *,
    ids: Sequence[str] | None = None, refit_noise: bool = False,
) -> MediaEmbeddings:
    """Read the project's embedding caches and retain only biological audio windows."""
    rows = manifest.loc[manifest["modality"] == modality]
    wanted = set(rows["id"] if ids is None else ids)
    if modality == "image":
        encoder = image_encoder_id(config)
        vectors = {}
        for record_id in rows.loc[rows["id"].isin(wanted), "id"]:
            vector = load_image_vector(record_id, config)
            if vector is not None:
                vectors[record_id] = vector[None, :]
        path = config.paths.cache / "quality" / "image.parquet"
        noise_ids = set()
        # A cached hybrid empty-frame head may have seen the held-out classes.
        independent = refit_noise or bool(config.holdout_species)
        if path.is_file():
            quality = pd.read_parquet(path)
            quality = quality.loc[quality["id"].isin(vectors) & quality["encoder"].eq(encoder)]
            scores = 1 - quality["zero_shot_p_animal"] if independent else quality["p_empty"]
            noise_ids = set(quality.loc[scores.ge(config.vision.empty_threshold), "id"])
        return MediaEmbeddings(vectors, noise_ids, encoder, "image_prompt" if independent else "image_empty")

    if modality != "audio":
        raise ValueError(f"Unknown modality {modality!r}")
    from .audio import cached_windows
    from .noise import NoiseHead, biological_windows, fit_noise_classifier

    records = validate_manifest(rows) if not rows.empty else []
    windows = cached_windows(config, records if refit_noise else [row for row in records if row.id in wanted])
    if windows.empty:
        return MediaEmbeddings({}, set(), "", "unavailable")
    if windows["encoder"].nunique() != 1:
        raise ValueError("Mixed encoders in audio windows. Rebuild the audio feature cache.")
    encoder = windows["encoder"].iloc[0]
    path = config.paths.heads / "audio_noise.json"
    if refit_noise:
        # Exclude every event containing a held-out class, including from the noise model.
        held_events = set(manifest.loc[manifest["label"].isin(config.holdout_species), "event_id"])
        safe = [row.model_copy(update={"split": "test"}) if row.event_id in held_events else row for row in records]
        noise_head, _ = fit_noise_classifier(windows, safe, config, evaluate=False)
    else:
        noise_head = NoiseHead.load(path) if path.is_file() else None
    windows = windows.loc[windows["id"].isin(wanted)].sort_values(["id", "window_index"]).copy()
    if windows.empty:
        return MediaEmbeddings({}, set(), encoder, "unavailable")
    windows["biological"] = biological_windows(windows, noise_head, config)
    fractions = windows.groupby("id")["biological"].mean()
    noise_ids = set(fractions.index[(fractions == 0) | (fractions < config.thresholds.biological_signal)])
    vectors = {
        record_id: np.stack([np.load(path, allow_pickle=False) for path in group["embedding_path"]])
        for record_id, group in windows.loc[windows["biological"]].groupby("id", sort=False)
    }
    return MediaEmbeddings(vectors, noise_ids, encoder, "audio_classifier" if noise_head else "audio_rules",
                           fractions.to_dict())


def fit_pca(vectors: np.ndarray, dimensions: int, seed: int) -> PCA:
    """Fit train-only PCA, bounded by the number of centered training samples."""
    return PCA(n_components=min(dimensions, vectors.shape[1], max(1, len(vectors) - 1)),
               random_state=seed).fit(vectors)


def pool_probabilities(probabilities: np.ndarray, lengths: Sequence[int], max_weight: float) -> np.ndarray:
    """Blend max and mean per class, then normalize each recording to sum to one."""
    if all(length == 1 for length in lengths):
        return probabilities
    groups = np.split(probabilities, np.cumsum(lengths)[:-1])
    pooled = np.stack([(1 - max_weight) * group.mean(axis=0) + max_weight * group.max(axis=0)
                       for group in groups])
    return pooled / pooled.sum(axis=1, keepdims=True)


def expected_calibration_error(probabilities: np.ndarray, targets: np.ndarray, bins: int = 10) -> float:
    """Return sample-weighted top-label confidence error in equal-width bins."""
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == targets
    bin_ids = np.minimum((confidence * bins).astype(int), bins - 1)
    confidence_sums = np.bincount(bin_ids, weights=confidence, minlength=bins)
    correct_sums = np.bincount(bin_ids, weights=correct, minlength=bins)
    return float(np.abs(correct_sums - confidence_sums).sum() / len(targets))


@dataclass
class SpeciesHead:
    """Persisted train-only preprocessing, classifier and validation temperature."""

    modality: Modality
    encoder: str
    pca: PCA | None
    classifier: LogisticRegression | MLPClassifier
    max_weight: float
    temperature: float
    calibration: dict[str, float | int]
    fit_id: str

    @property
    def classes(self) -> list[str]:
        return self.classifier.classes_.tolist()

    def logits(self, vectors: np.ndarray) -> np.ndarray:
        features = normalize(vectors)
        if self.pca is not None:
            features = self.pca.transform(features)
        if isinstance(self.classifier, MLPClassifier):
            return np.log(np.clip(self.classifier.predict_proba(features).astype(float), 1e-300, 1.0))
        logits = self.classifier.decision_function(features)
        if logits.ndim == 1:
            # Binary lbfgs stores one log-odds column.
            return np.column_stack((np.zeros_like(logits), logits))
        return logits

    def probabilities(self, embeddings: MediaEmbeddings, ids: Sequence[str]) -> DataFrame:
        """Return calibrated rows in request order, with NaN for unscorable media."""
        if embeddings.vectors and embeddings.encoder != self.encoder:
            raise ValueError(f"{self.modality} embeddings use a different encoder from the head")
        present = [record_id for record_id in dict.fromkeys(ids) if record_id in embeddings.vectors]
        index = pd.Index(ids, name="id")
        if not present:
            return DataFrame(np.nan, index=index, columns=self.classes)
        groups = [embeddings.vectors[record_id] for record_id in present]
        logits = self.logits(np.concatenate(groups))
        probabilities = pool_probabilities(softmax(logits / self.temperature, axis=1),
                                           [len(group) for group in groups], self.max_weight)
        return DataFrame(probabilities, index=present, columns=self.classes).reindex(index)


def _warm_classifier(head: SpeciesHead, labels: np.ndarray) -> LogisticRegression | MLPClassifier:
    """Expand the existing output layer in sorted class order, reusing all old parameters."""
    classifier = deepcopy(head.classifier)
    classifier.set_params(warm_start=True)
    classes = np.unique(labels)
    if not set(head.classes) < set(classes):
        raise ValueError("Warm class growth requires every old class and at least one new class")
    positions = np.searchsorted(classes, head.classes)
    mlp = isinstance(classifier, MLPClassifier)
    old_weights = classifier.coefs_[-1] if mlp else classifier.coef_.T
    old_bias = classifier.intercepts_[-1] if mlp else classifier.intercept_
    if len(head.classes) == 2:
        old_weights = np.column_stack((-old_weights[:, 0], old_weights[:, 0])) / 2
        old_bias = np.array([-old_bias[0], old_bias[0]]) / 2
    weights = np.zeros((old_weights.shape[0], len(classes)), dtype=old_weights.dtype)
    bias = np.full(len(classes), -2.0, dtype=old_bias.dtype)
    weights[:, positions], bias[positions] = old_weights, old_bias
    if mlp:
        # sklearn's warm-start check and output activation both use the expanded label encoder.
        classifier._label_binarizer = LabelBinarizer().fit(classes)
        classifier.classes_ = classes
        classifier.coefs_[-1], classifier.intercepts_[-1] = weights, bias
        classifier.out_activation_ = "softmax"
    else:
        classifier.coef_, classifier.intercept_ = weights.T, bias
    return classifier


def fit_species_head(
    modality: Modality, train: DataFrame, val: DataFrame, embeddings: MediaEmbeddings, config: ProjectConfig,
    *, initial_head: SpeciesHead | None = None,
) -> SpeciesHead:
    """Fit on train IDs only and minimize recording-level validation log loss."""
    settings = config.classification
    train = train.loc[train["id"].isin(embeddings.vectors)]
    if train["label"].nunique() < 2:
        raise ValueError(f"{modality} needs cached training embeddings for at least two known species")
    val = val.loc[val["id"].isin(embeddings.vectors) & val["label"].isin(train["label"])]
    if val.empty:
        raise ValueError(f"{modality} needs cached known-species validation samples to calibrate")
    groups = [embeddings.vectors[record_id] for record_id in train["id"]]
    lengths = [len(group) for group in groups]
    features = normalize(np.concatenate(groups))
    pca = initial_head.pca if initial_head else (
        fit_pca(features, settings.pca_dims, config.seed) if settings.pca_dims else None)
    if pca is not None:
        features = pca.transform(features)
    labels = np.repeat(train["label"].to_numpy(dtype=str), lengths)
    if initial_head is not None:
        if initial_head.modality != modality or initial_head.encoder != embeddings.encoder:
            raise ValueError("The original species head and replay embeddings must use the same encoder")
        classifier = _warm_classifier(initial_head, labels)
    elif settings.use_mlp or config.models.classifier == "mlp":
        classifier = MLPClassifier(hidden_layer_sizes=(settings.mlp_hidden_units,), solver="lbfgs",
                                   alpha=1 / settings.c, max_iter=500, random_state=config.seed)
    else:
        # lbfgs uses multinomial loss when there are more than two classes.
        classifier = LogisticRegression(C=settings.c, class_weight="balanced", solver="lbfgs",
                                        max_iter=500, random_state=config.seed)
    classifier.fit(features, labels)
    max_weight = initial_head.max_weight if initial_head else settings.audio_max_weight
    head = SpeciesHead(modality, embeddings.encoder, pca, classifier, max_weight, 1.0, {}, uuid4().hex)
    groups = [embeddings.vectors[record_id] for record_id in val["id"]]
    lengths = [len(group) for group in groups]
    logits = head.logits(np.concatenate(groups))
    targets = np.searchsorted(classifier.classes_, val["label"].to_numpy(dtype=str))

    def probabilities(log_temperature: float) -> np.ndarray:
        return pool_probabilities(softmax(logits / np.exp(log_temperature), axis=1), lengths, head.max_weight)

    def loss(log_temperature: float) -> float:
        true_probs = probabilities(log_temperature)[np.arange(len(targets)), targets]
        return float(-np.log(np.clip(true_probs, 1e-300, 1.0)).mean())

    result = minimize_scalar(loss, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    optimum = float(result.x) if result.success and result.fun < loss(0) else 0.0
    head.temperature = float(np.exp(optimum))
    head.calibration = {
        "ece_before": expected_calibration_error(probabilities(0), targets, settings.ece_bins),
        "ece_after": expected_calibration_error(probabilities(optimum), targets, settings.ece_bins),
        "temperature": head.temperature,
        "validation_samples": len(targets),
    }
    return head


def fitting_splits(manifest: DataFrame, modality: Modality, config: ProjectConfig) -> tuple[DataFrame, DataFrame]:
    """Exclude held-out labels and their entire events from species fitting."""
    held_events = set(manifest.loc[manifest["label"].isin(config.holdout_species), "event_id"])
    eligible = manifest.loc[~manifest["event_id"].isin(held_events)]
    return species_rows(eligible, modality, "train"), species_rows(eligible, modality, "val")


def save_head(head: SpeciesHead, config: ProjectConfig) -> Path:
    """Atomically save a local, trusted classifier artifact."""
    path = config.paths.models / f"{head.modality}_head.joblib"
    atomic_write(path, lambda temporary: joblib.dump(head, temporary))
    return path


def load_head(modality: Modality, config: ProjectConfig | None = None) -> SpeciesHead:
    """Load the locally trained classifier for a modality."""
    config = config or get_config()
    head = joblib.load(config.paths.models / f"{modality}_head.joblib")
    if not isinstance(head, SpeciesHead) or head.modality != modality:
        raise ValueError(f"Invalid species head for {modality}")
    return head


def _report_calibration(head: SpeciesHead) -> None:
    print(f"{head.modality} validation ECE {head.calibration['ece_before']:.4f} before, "
          f"{head.calibration['ece_after']:.4f} after (n={head.calibration['validation_samples']})")


def fit_head(
    modality: Modality, config: ProjectConfig | None = None, *, manifest: DataFrame | None = None,
    embeddings: MediaEmbeddings | None = None,
) -> Path:
    """Fit and persist the species head, printing its validation calibration report."""
    config = config or get_config()
    manifest = pd.read_parquet(config.paths.manifest) if manifest is None else manifest
    train, val = fitting_splits(manifest, modality, config)
    if embeddings is None:
        embeddings = load_embeddings(modality, manifest, config, ids=[*train["id"], *val["id"]],
                                     refit_noise=bool(config.holdout_species))
    head = fit_species_head(modality, train, val, embeddings, config)
    _report_calibration(head)
    return save_head(head, config)


def predict_proba(modality: Modality, ids: Sequence[str], config: ProjectConfig | None = None) -> DataFrame:
    """Predict calibrated probabilities for the given image or recording IDs."""
    config = config or get_config()
    head = load_head(modality, config)
    manifest = pd.read_parquet(config.paths.manifest)
    return head.probabilities(load_embeddings(modality, manifest, config, ids=ids,
                                             refit_noise=bool(config.holdout_species)), ids)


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


def _save_image_prototypes(manifest: DataFrame, config: ProjectConfig) -> None:
    """Refresh CLIP prototypes used by existing Adaption promotion tooling."""
    training = training_image_vectors(manifest, config)
    if not training:
        return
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


def train_heads(manifest: DataFrame, config: ProjectConfig) -> None:
    """Train and publish a calibrated species head and gate per available modality."""
    from .adapt import reviewed_training_splits
    from .novelty import fit_open_set_gate, save_gate

    fitted = False
    for modality in MODALITIES:
        train, val, promoted = reviewed_training_splits(manifest, modality, config)
        if train.empty:
            continue
        embeddings = load_embeddings(modality, manifest, config, ids=[*train["id"], *val["id"]],
                                     refit_noise=bool(config.holdout_species))
        head = fit_species_head(modality, train, val, embeddings, config)
        gate = fit_open_set_gate(head, train, val, embeddings, config, promoted=promoted)
        _report_calibration(head)
        save_head(head, config)
        save_gate(gate, config)
        fitted = True
    if not fitted:
        raise ValueError("The manifest has no labeled known-species training rows")
    _save_image_prototypes(manifest, config)


def predict_events(
    manifest: DataFrame, config: ProjectConfig, *,
    fitted: dict[Modality, tuple[SpeciesHead, OpenSetGate, MediaEmbeddings]] | None = None,
) -> list[Prediction]:
    """Run adaptive fusion and ecological reweighting on the current manifest."""
    from .ecology import EcologyPrior
    from .fusion import Reliability
    from .fusion_events import event_prediction, group_events
    from .fusion_inputs import collect_observations, reliability_for

    observations, heads = collect_observations(manifest, config, fitted=fitted)
    reliability = reliability_for(observations, heads, manifest, config) if fitted is None else Reliability({})
    prior = EcologyPrior.load(config)
    predictions = [event_prediction(event_id, event, reliability, prior, config)
                   for event_id, event in group_events(manifest, observations).items()]
    if fitted is None:
        from .adapt import reviewed_predictions

        return reviewed_predictions(predictions, config)
    return predictions
