"""Lightweight recognition heads and validation-calibrated open-set gates."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.features import Cache, Features, unit
from src.schema import MODALITIES, NOISE, ManifestRow

LOG = logging.getLogger(__name__)


@dataclass
class SpeciesHead:
    """One-vs-rest classifier, training prototype and held-out gate statistics."""

    classifier: LogisticRegression | None
    prototype: np.ndarray
    threshold: float | None
    calibration_events: int

    def scores(self, vectors: np.ndarray) -> np.ndarray:
        """Return independent scores so multiple species can be active."""
        if self.classifier is not None:
            return self.classifier.predict_proba(vectors)[:, 1]
        return np.clip(vectors @ self.prototype, 0, 1)


def learn_threshold(distances: list[float], settings: dict[str, Any]) -> float | None:
    """Calibrate the class radius from whole validation events."""
    if len(distances) < settings["minimum_calibration_events"]:
        return None
    return max(1e-6, float(np.quantile(distances, settings["gate_quantile"])))


def _foreground(features: Features, biological_min: float, modality: str) -> np.ndarray:
    scores = np.asarray([region["biological"] for region in features.regions])
    # For labeled training examples, a missed audio tag can still contribute one window.
    mask = scores >= biological_min
    if modality == "audio" and not mask.any() and scores.max() > 0:
        mask[int(np.argmax(scores))] = True
    return features.vectors[mask]


def fit_heads(
    rows: list[ManifestRow], cache: Cache, settings: dict[str, Any],
    overrides: dict[str, tuple[str, str]] | None = None,
) -> dict[str, dict[str, SpeciesHead]]:
    """Fit heads on train events only and calibrate radii on separate val events."""
    samples: dict[str, list[tuple[str, np.ndarray, str]]] = {name: [] for name in MODALITIES}
    validation: dict[tuple[str, str, str], list[np.ndarray]] = defaultdict(list)
    for row in rows:
        label, split = (overrides or {}).get(row["event_id"], (row["label"], row["split"]))
        if split not in ("train", "val") or label is None or row["synthetic_pairing"]:
            continue
        features = cache.get(row)
        if features is None:
            continue
        vectors = features.vectors if label == NOISE else _foreground(
            features, settings["biological_min"], row["modality"],
        )
        if not len(vectors):
            continue
        if split == "train":
            samples[row["modality"]].append((label, vectors, row["event_id"]))
        elif label != NOISE:
            validation[(row["modality"], label, row["event_id"])].append(vectors)
    heads: dict[str, dict[str, SpeciesHead]] = {name: {} for name in MODALITIES}
    for modality, media in samples.items():
        if not media:
            continue
        vectors = np.concatenate([item[1] for item in media])
        labels = np.repeat([item[0] for item in media], [len(item[1]) for item in media])
        by_event: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
        for label, batch, event in media:
            by_event[(label, event)].append(batch)
        weights = np.concatenate([
            np.full(len(batch), 1 / sum(map(len, by_event[(label, event)])))
            for label, batch, event in media
        ])
        for label in sorted(set(labels) - {NOISE}):
            positives = labels == label
            means = [unit(np.concatenate(arrays).mean(axis=0))
                     for (name, _), arrays in by_event.items() if name == label]
            prototype = unit(np.asarray(means).mean(axis=0))
            classifier = None
            if not positives.all():
                balanced = weights.copy()
                for mask in (positives, ~positives):
                    balanced[mask] *= weights.sum() / (2 * weights[mask].sum())
                classifier = LogisticRegression(C=12, random_state=settings["seed"], max_iter=500)
                classifier.fit(vectors, positives, sample_weight=balanced)
            distances = [
                float(np.max(np.clip(1 - np.concatenate(batches) @ prototype, 0, 2)))
                for (source, name, _), batches in validation.items() if (source, name) == (modality, label)
            ]
            threshold = learn_threshold(distances, settings)
            if threshold is None:
                LOG.warning("%s %s cannot be accepted without more validation events", modality, label)
            heads[modality][label] = SpeciesHead(classifier, prototype, threshold, len(distances))
    return heads


def region_candidates(
    vectors: np.ndarray, heads: dict[str, SpeciesHead], settings: dict[str, Any],
    global_gate: bool = False,
) -> tuple[list[dict[str, float]], list[dict[str, float]], list[float]]:
    """Return raw scores, gate-passing scores and relative distance per region."""
    all_scores: list[dict[str, float]] = [{} for _ in vectors]
    accepted: list[dict[str, float]] = [{} for _ in vectors]
    ratios = [2.0] * len(vectors)
    calibrated = [head.threshold for head in heads.values() if head.threshold is not None]
    shared = float(np.median(calibrated)) if calibrated else None
    for label, head in sorted(heads.items()):
        radius = shared if global_gate and head.threshold is not None else head.threshold
        for i, (probability, distance) in enumerate(zip(head.scores(vectors), np.clip(1 - vectors @ head.prototype, 0, 2))):
            all_scores[i][label] = float(probability)
            if radius is None:
                continue
            ratios[i] = min(ratios[i], float(distance / radius))
            if probability >= settings["class_probability_min"] and distance <= radius:
                accepted[i][label] = float(probability)
    return all_scores, accepted, ratios
