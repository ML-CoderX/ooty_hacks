"""Adaptive reliability, log pooling, and conflict checks for modality heads."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression

from .config import ProjectConfig
from .logging_utils import get_logger
from .schema import Candidate, ConflictDetails, Modality, ModalityWeights, Quality, State

LOG = get_logger(__name__)
MODALITIES: tuple[Modality, ...] = ("audio", "image")


@dataclass(frozen=True)
class ModalitySignal:
    """Calibrated scores and an upstream open-set decision for one modality."""

    probabilities: Mapping[str, float]
    novelty: float = 0.0
    state: State = State.KNOWN


@dataclass(frozen=True)
class ReliabilityExample:
    """One clean or simulated validation observation and its measured head outcome."""

    event_id: str
    modality: Modality
    quality: Quality
    correct: bool
    augmented: bool = False


@dataclass(frozen=True)
class Reliability:
    """Fitted logistic coefficients keyed by modality, with a configured fallback."""

    coefficients: dict[Modality, tuple[float, ...]]

    def predict(self, modality: Modality, quality: Quality, config: ProjectConfig) -> float:
        """Use the sigmoid model where fitted and a quality-weighted base otherwise."""
        features = quality_features(modality, quality)
        coefficients = self.coefficients.get(modality)
        if coefficients is not None:
            return float(expit(np.dot(coefficients[1:], features) + coefficients[0]))
        weight = config.fusion.fallback_quality_weight
        base = config.fusion.audio_fallback if modality == "audio" else config.fusion.image_fallback
        return float(base * (1 - weight + weight * features.mean()))


def quality_features(modality: Modality, quality: Quality) -> np.ndarray:
    """Scale quality features to [0, 1], treating absent values as neutral."""
    def neutral(value: float | None) -> float:
        return 0.5 if value is None else value

    if modality == "audio":
        snr = 0.5 if quality.audio_snr_db is None else expit((quality.audio_snr_db - 8) / 8)
        return np.array([snr, neutral(quality.audio_biological_fraction)])
    brightness = 0.5 if quality.image_brightness is None else 1 - 2 * abs(quality.image_brightness - 0.5)
    return np.array([neutral(quality.image_blur), 1 - neutral(quality.image_occlusion), brightness])


def fit_reliability(examples: Sequence[ReliabilityExample], config: ProjectConfig) -> Reliability:
    """Fit per-modality correctness and fall back when independent validation support is small."""
    coefficients = {}
    for modality in MODALITIES:
        usable = [sample for sample in examples if sample.modality == modality]
        support = {sample.event_id for sample in usable if not sample.augmented}
        labels = [int(sample.correct) for sample in usable]
        if len(support) < config.fusion.min_validation or len(set(labels)) < 2:
            LOG.info("Adaptive fusion %s uses configured fallback (%d validation events, %d outcomes)",
                     modality, len(support), len(set(labels)))
            continue
        features = np.stack([quality_features(modality, sample.quality) for sample in usable])
        head = LogisticRegression(C=5, random_state=config.seed).fit(features, labels)
        coefficients[modality] = tuple(float(value) for value in [head.intercept_[0], *head.coef_[0]])
        LOG.info("Adaptive fusion fitted %s reliability on %d validation events and %d scored augmentations",
                 modality, len(support), sum(sample.augmented for sample in usable))
    return Reliability(coefficients)


@dataclass(frozen=True)
class Fused:
    """Log-pooled posterior, relative novelty support, and any claim disagreement."""

    probabilities: dict[str, float]
    weights: ModalityWeights
    modalities: list[Modality]
    novelty: float
    novelty_support: dict[Modality, float]
    conflict: bool
    details: ConflictDetails | None


def ranked(probabilities: Mapping[str, float], count: int = 5) -> list[Candidate]:
    """Return sorted labels with deterministic tie-breaking."""
    labels = sorted(probabilities, key=lambda label: (-probabilities[label], label))
    return [Candidate(species=label, prob=probabilities[label]) for label in labels[:count]]


def modality_weights(reliabilities: Mapping[Modality, float]) -> ModalityWeights:
    """Normalize present reliabilities and use equal weights if all are zero."""
    total = sum(reliabilities.values())
    weights = {modality: (value / total if total else 1 / len(reliabilities))
               for modality, value in reliabilities.items()}
    return ModalityWeights(audio=weights.get("audio", 0), image=weights.get("image", 0))


def combine_modalities(signals: Mapping[Modality, ModalitySignal], quality: Quality, config: ProjectConfig,
                       reliability: Reliability | None = None, *, equal: bool = False) -> Fused:
    """Pool supported log probabilities and preserve the best-supported novelty signal."""
    available = [name for name in MODALITIES if name in signals and signals[name].probabilities
                 and signals[name].state != State.NOISE]
    estimator = reliability if reliability is not None else Reliability({})
    reliabilities = {name: 1.0 if equal else estimator.predict(name, quality, config) for name in available}
    weights = modality_weights(reliabilities)
    pool: dict[str, dict[str, float]] = {}
    for name in available:
        raw = signals[name].probabilities
        values = np.asarray(list(raw.values()), dtype=float)
        if (not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1) or values.sum() <= 0
                or not 0 <= signals[name].novelty <= 1):
            raise ValueError(f"Invalid calibrated scores or novelty for {name}")
        pool[name] = dict(zip(raw, values / values.sum()))
    classes = sorted({label for values in pool.values() for label in values})
    fused = {}
    if len(available) == 1:
        fused = pool[available[0]]
    elif classes:
        logits = np.zeros(len(classes))
        for name in available:
            # A head with a narrower taxonomy supplies neutral evidence for unsupported labels.
            uniform = 1 / len(classes)
            probs = [pool[name].get(label, uniform) for label in classes]
            logits += getattr(weights, name) * np.log(np.maximum(probs, 1e-12))
        fused = dict(zip(classes, map(float, softmax(logits))))
    largest = max(reliabilities.values(), default=0.0)
    support = {name: (value / largest if largest else 1.0) for name, value in reliabilities.items()}
    novelty = max((signals[name].novelty * weight for name, weight in support.items()), default=0.0)
    conflict, details = False, None
    if len(available) == 2:
        audio, image = (ranked(pool[name], 1)[0] for name in MODALITIES)
        if audio.species != image.species and min(audio.prob, image.prob) > config.thresholds.conflict_conf:
            winners = ranked(fused, 2)
            margin = winners[0].prob - winners[1].prob
            independent = not (set(pool["audio"]) & set(pool["image"]))
            conflict = not independent
            resolution = ("separate_subjects" if independent else
                          "kept_with_penalty" if margin > config.thresholds.conflict_margin else "ambiguous")
            details = ConflictDetails(audio=audio, image=image, posterior_margin=margin, resolution=resolution)
    return Fused(fused, weights, available, novelty, support, conflict, details)


def fuse_modalities(
    scores: dict[Modality, dict[str, float]], quality: Quality, config: ProjectConfig,
) -> tuple[dict[str, float], ModalityWeights]:
    """Return fused class probabilities and normalized weights for simple callers."""
    result = combine_modalities({name: ModalitySignal(row) for name, row in scores.items()}, quality, config)
    return result.probabilities, result.weights
