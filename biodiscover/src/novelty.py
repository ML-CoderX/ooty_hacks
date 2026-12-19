"""Score distance from known species and calibrate an adaptive open-set gate."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import joblib
import numpy as np
import pandas as pd
from filelock import FileLock
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from .classify import MediaEmbeddings, SpeciesHead, fit_pca, fitting_splits, load_embeddings, load_head
from .config import ProjectConfig, get_config
from .schema import Modality, State, atomic_write, save_json

COMPONENTS = ("mahalanobis", "knn_cosine", "max_softmax")
MIN_CLASS_SUPPORT = 10


@dataclass(frozen=True)
class ClassThreshold:
    threshold: float
    support: int
    low_support: bool


@dataclass(frozen=True)
class GateThresholds:
    target_tpr: float
    global_threshold: float
    per_class: dict[str, ClassThreshold]

    def for_class(self, label: str | None, *, adaptive: bool = True) -> float:
        if adaptive and label in self.per_class:
            return self.per_class[label].threshold
        return self.global_threshold


def fit_thresholds(
    distances: Mapping[str, Sequence[float]], config: ProjectConfig, *, promoted: frozenset[str] = frozenset(),
) -> GateThresholds:
    """Fit the smallest observed threshold retaining at least target_tpr per class.

    Validation scores are grouped by true species. Inference looks up the
    predicted species. Classes below ten scored observations use the pooled
    order statistic. Ties at the threshold are retained.
    """
    values = {name: list(scores) for name, scores in distances.items()}
    pooled = [score for scores in values.values() for score in scores]
    if not pooled or any(not 0 <= score <= 1 for score in pooled):
        raise ValueError("Threshold fitting requires finite validation novelty scores in [0, 1]")

    def cutoff(scores: list[float]) -> float:
        index = math.ceil(config.target_tpr * len(scores)) - 1
        return float(sorted(scores)[index])

    global_threshold = cutoff(pooled)
    per_class = {}
    for name, scores in sorted(values.items()):
        low_support = len(scores) < MIN_CLASS_SUPPORT
        if name in promoted and scores:
            # Retain the validation quantile beyond the configured ambiguity band.
            threshold = min(1.0, math.nextafter(cutoff(scores) + config.novelty.borderline_margin, math.inf))
        else:
            threshold = global_threshold if low_support else cutoff(scores)
        per_class[name] = ClassThreshold(threshold, len(scores), low_support)
    return GateThresholds(config.target_tpr, global_threshold, per_class)


def decide_state(
    noise: bool, score: float, threshold: float, probabilities: Sequence[float], *,
    borderline_margin: float, probability_margin: float,
) -> tuple[State, str]:
    """Apply noise, novelty, borderline and probability-margin checks in order."""
    if noise:
        return State.NOISE, "noise_gate"
    if score > threshold:
        return State.NOVEL, "high_novelty"
    if score >= threshold - borderline_margin:
        return State.AMBIGUOUS, "borderline"
    top = sorted(probabilities)[-2:]
    if len(top) == 2 and top[1] - top[0] < probability_margin:
        return State.AMBIGUOUS, "low_margin"
    return State.KNOWN, "ok"


def _representative(embeddings: MediaEmbeddings, ids: Sequence[str]) -> np.ndarray:
    return np.stack([normalize(embeddings.vectors[record_id]).mean(axis=0) for record_id in ids])


def novelty_score(
    raw_scores: np.ndarray, center: np.ndarray, scale: np.ndarray, weights: Sequence[float],
) -> np.ndarray:
    """Return sum(w_j * (0.5 + atan((s_j - center_j) / scale_j) / pi)) / sum(w_j).

    The components s_j are nearest-centroid Mahalanobis distance, mean cosine
    kNN distance and 1 - max calibrated probability. Center is the median and
    scale the interquartile range, fitted on known train and validation scores.
    Smooth scaling preserves score ordering outside the calibration range.
    """
    normalized = 0.5 + np.arctan((raw_scores - center) / scale) / np.pi
    return normalized @ (np.asarray(weights) / sum(weights))


@dataclass
class NoveltyModel:
    """Train-only PCA and distance estimators with calibrated score normalization."""

    modality: Modality
    fit_id: str
    pca: PCA
    centroids: np.ndarray
    precision: np.ndarray
    neighbors: NearestNeighbors
    k: int
    center: np.ndarray
    scale: np.ndarray
    weights: tuple[float, float, float]

    def raw_scores(
        self, points: np.ndarray, probabilities: np.ndarray, *, training: bool = False,
    ) -> np.ndarray:
        # Loop over classes to keep the temporary arrays two-dimensional.
        squared_distances = []
        for centroid in self.centroids:
            delta = points - centroid
            squared_distances.append(np.einsum("ij,ij->i", delta @ self.precision, delta))
        mahalanobis = np.sqrt(np.maximum(np.min(squared_distances, axis=0), 0))
        if training:
            # Omitting X asks sklearn for each training sample's neighbors, excluding itself.
            distances = self.neighbors.kneighbors(n_neighbors=min(self.k, len(points) - 1))[0]
        else:
            distances = self.neighbors.kneighbors(points, n_neighbors=self.k)[0]
        return np.column_stack((mahalanobis, distances.mean(axis=1), 1 - probabilities.max(axis=1)))

    def score(self, embeddings: MediaEmbeddings, probabilities: pd.DataFrame) -> pd.DataFrame:
        """Return raw components and their combined score in request order."""
        valid = probabilities.notna().all(axis=1)
        output = pd.DataFrame(np.nan, index=probabilities.index, columns=[*COMPONENTS, "novelty_score"])
        if valid.any():
            points = self.pca.transform(_representative(embeddings, probabilities.index[valid]))
            raw = self.raw_scores(points, probabilities.loc[valid].to_numpy())
            output.loc[valid, list(COMPONENTS)] = raw
            output.loc[valid, "novelty_score"] = novelty_score(raw, self.center, self.scale, self.weights)
        return output


@dataclass
class OpenSetGate:
    model: NoveltyModel
    thresholds: GateThresholds

    def assess(
        self, head: SpeciesHead, embeddings: MediaEmbeddings, ids: Sequence[str], config: ProjectConfig,
        *, adaptive: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return probabilities and open-set decisions, including scores and reason codes."""
        if self.model.fit_id != head.fit_id:
            raise ValueError(f"{head.modality} head and gate are from different fits. Retrain the gate.")
        probabilities = head.probabilities(embeddings, ids)
        scores = self.model.score(embeddings, probabilities)
        return probabilities, self.decisions(probabilities, scores, embeddings.noise_ids, config, adaptive=adaptive)

    def decisions(
        self, probabilities: pd.DataFrame, scores: pd.DataFrame, noise_ids: set[str], config: ProjectConfig,
        *, adaptive: bool = True,
    ) -> pd.DataFrame:
        """Apply either threshold policy to the same scored observations."""
        decisions = []
        for record_id, score, probs in zip(scores.index, scores["novelty_score"], probabilities.to_numpy()):
            label = probabilities.columns[int(probs.argmax())] if np.isfinite(score) else None
            threshold = self.thresholds.for_class(label, adaptive=adaptive)
            noise = record_id in noise_ids
            if label is not None or noise:
                state, reason = decide_state(noise, score, threshold, probs,
                                             borderline_margin=config.novelty.borderline_margin,
                                             probability_margin=config.novelty.probability_margin)
            else:
                state, reason = None, None
            decisions.append((label, threshold, state, reason))
        result = scores.copy()
        columns = ["predicted_class", "threshold", "state", "reason_code"]
        decision_frame = pd.DataFrame(decisions, index=scores.index, columns=columns, dtype=object)
        result[columns] = decision_frame.astype({"threshold": float})
        return result


def fit_open_set_gate(
    head: SpeciesHead, train: pd.DataFrame, val: pd.DataFrame, embeddings: MediaEmbeddings, config: ProjectConfig,
    *, promoted: frozenset[str] = frozenset(),
) -> OpenSetGate:
    """Fit novelty geometry on train and score calibration/thresholds on known validation."""
    train = train.loc[train["id"].isin(embeddings.vectors) & train["label"].isin(head.classes)]
    val = val.loc[val["id"].isin(embeddings.vectors) & val["label"].isin(head.classes)]
    if set(train["label"]) != set(head.classes):
        raise ValueError(f"{head.modality} gate requires training embeddings for every head class")
    if val.empty:
        raise ValueError(f"{head.modality} needs known validation samples to fit novelty thresholds")
    settings = config.novelty
    vectors = _representative(embeddings, train["id"])
    pca = fit_pca(vectors, settings.pca_dims, config.seed)
    points = pca.transform(vectors)
    labels = train["label"].to_numpy()
    centroids = np.stack([points[labels == label].mean(axis=0) for label in head.classes])
    residuals = points - centroids[np.searchsorted(head.classes, labels)]
    precision = LedoitWolf(assume_centered=True).fit(residuals).precision_
    if not np.any(precision):
        # Identical within-class vectors give zero covariance even with shrinkage.
        variance = max(float(points.var()), np.finfo(float).eps)
        precision = np.eye(points.shape[1]) / variance
    neighbors = NearestNeighbors(metric="cosine", algorithm="brute").fit(points)
    model = NoveltyModel(head.modality, head.fit_id, pca, centroids, precision, neighbors,
                         min(settings.k, len(train)), np.zeros(3), np.ones(3), settings.weights)
    train_probs = head.probabilities(embeddings, train["id"]).to_numpy()
    val_probs = head.probabilities(embeddings, val["id"]).to_numpy()
    train_raw = model.raw_scores(points, train_probs, training=True)
    val_raw = model.raw_scores(pca.transform(_representative(embeddings, val["id"])), val_probs)
    reference = np.vstack((train_raw, val_raw))
    low, model.center, high = np.quantile(reference, [0.25, 0.5, 0.75], axis=0)
    # Constant components have no spread to estimate. Use a neutral unit scale.
    model.scale = np.where(high - low > 1e-12, high - low, 1.0)
    scores = novelty_score(val_raw, model.center, model.scale, model.weights)
    thresholds = fit_thresholds({label: scores[val["label"].to_numpy() == label] for label in head.classes}, config,
                                promoted=promoted)
    return OpenSetGate(model, thresholds)


def save_gate(gate: OpenSetGate, config: ProjectConfig) -> None:
    """Publish the model and its inspectable, version-matched thresholds."""
    root = config.paths.models
    root.mkdir(parents=True, exist_ok=True)
    path = root / "thresholds.json"
    modality = gate.model.modality
    with FileLock(str(path) + ".lock"):
        payload = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        payload[modality] = {"fit_id": gate.model.fit_id, **asdict(gate.thresholds)}
        atomic_write(root / f"{modality}_novelty.joblib", lambda temporary: joblib.dump(gate.model, temporary))
        save_json(path, payload)


def load_gate(modality: Modality, config: ProjectConfig | None = None) -> OpenSetGate:
    """Load the locally trained novelty model and thresholds."""
    config = config or get_config()
    root = config.paths.models
    path = root / "thresholds.json"
    model = joblib.load(root / f"{modality}_novelty.joblib")
    payload = json.loads(path.read_text(encoding="utf-8"))[modality]
    if not isinstance(model, NoveltyModel) or model.modality != modality or model.fit_id != payload["fit_id"]:
        raise ValueError(f"Mismatched {modality} novelty artifacts. Retrain the gate.")
    thresholds = GateThresholds(payload["target_tpr"], payload["global_threshold"],
                                {name: ClassThreshold(**values) for name, values in payload["per_class"].items()})
    return OpenSetGate(model, thresholds)


def fit_gate(
    modality: Modality, config: ProjectConfig | None = None, *, manifest: pd.DataFrame | None = None,
    embeddings: MediaEmbeddings | None = None,
) -> OpenSetGate:
    """Fit and persist the novelty gate for an already-fitted species head."""
    config = config or get_config()
    manifest = pd.read_parquet(config.paths.manifest) if manifest is None else manifest
    train, val = fitting_splits(manifest, modality, config)
    if embeddings is None:
        embeddings = load_embeddings(modality, manifest, config, ids=[*train["id"], *val["id"]],
                                     refit_noise=bool(config.holdout_species))
    gate = fit_open_set_gate(load_head(modality, config), train, val, embeddings, config)
    save_gate(gate, config)
    return gate


def predict_open_set(
    modality: Modality, ids: Sequence[str], config: ProjectConfig | None = None, *, adaptive: bool = True,
) -> pd.DataFrame:
    """Return novelty scores, states and reasons for the requested IDs."""
    config = config or get_config()
    manifest = pd.read_parquet(config.paths.manifest)
    embeddings = load_embeddings(modality, manifest, config, ids=ids, refit_noise=bool(config.holdout_species))
    _, decisions = load_gate(modality, config).assess(load_head(modality, config), embeddings, ids, config,
                                                     adaptive=adaptive)
    return decisions
