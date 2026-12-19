"""Discover candidate groups from cached multimodal event embeddings."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import softmax
from sklearn.cluster import AgglomerativeClustering, HDBSCAN
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .classify import MODALITIES, MediaEmbeddings, fit_pca, load_embeddings
from .config import ROOT, ProjectConfig
from .logging_utils import get_logger
from .schema import ClusterRecord, ManifestRow, Modality, Prediction, State, atomic_write
from .vision import encode_images, load_image_views
from .vision_signal import degrade_image, load_image

LOG = get_logger(__name__)
COORDINATE_SCHEMA = pa.schema([
    pa.field("event_id", pa.string(), nullable=False),
    pa.field("x", pa.float64()), pa.field("y", pa.float64()),
    pa.field("has_audio", pa.bool_(), nullable=False), pa.field("has_image", pa.bool_(), nullable=False),
    pa.field("state", pa.string(), nullable=False), pa.field("cluster_id", pa.int64(), nullable=False),
])


@dataclass
class Discovery:
    predictions: list[Prediction]
    clusters: list[ClusterRecord]
    coordinates: pd.DataFrame
    metrics: dict


def _image_augmentations(rows: pd.DataFrame, ids: set[str], config: ProjectConfig, rng,
                         *, augment_media: bool = True) -> dict:
    """Pair cached spatial jitter with a fresh, blurred jittered crop of real media."""
    crops, pending_ids, pending = {}, [], []

    def flush() -> None:
        if pending:
            for record_id, vector in zip(pending_ids, encode_images(pending, config)):
                crops[record_id][1] = vector
            pending_ids.clear()
            pending.clear()

    for row in rows.loc[rows["id"].isin(ids)].itertuples():
        views = load_image_views(row.id, config)
        if views is not None:
            crops[row.id] = list(views[rng.integers(0, len(views), size=2)].copy())
        if not augment_media or row.source_dataset.startswith(("fixture:", "stub_")) or views is None:
            continue
        try:
            image = load_image(ROOT / row.path)
        except OSError:
            continue
        w, h = image.size
        x, y = rng.uniform(0, 0.16, 2)
        crop = image.crop((int(w * x), int(h * y), max(1, int(w * (x + 0.84))), max(1, int(h * (y + 0.84)))))
        pending_ids.append(row.id)
        pending.append(degrade_image(crop, "blur", int(rng.integers(1, 3))))
        if len(pending) == config.vision.batch_size:
            flush()
    flush()
    return crops


def _noisy_audio(rows: pd.DataFrame, encoder: str, config: ProjectConfig) -> dict[str, np.ndarray]:
    """Encode a noisy crop per real recording and reuse it across holdout draws."""
    from .audio import encode_windows
    from .audio_model import load_encoder
    from .audio_signal import iter_windows, load_audio
    from .fusion_inputs import _cached_augmented
    from .noise import white_noise

    noisy = {}
    model = None
    settings = config.audio
    for record in rows.to_dict("records"):
        if record["source_dataset"].startswith(("fixture:", "stub_")):
            continue
        row = ManifestRow.model_validate(record)

        def create():
            nonlocal model
            generator = np.random.default_rng([config.seed, crc32(row.id.encode())])
            wave, _ = load_audio(ROOT / row.path)
            wave = white_noise(wave, 15.0, generator)
            windows = [window for _, _, window in iter_windows(wave, settings)]
            length = max(1, len(windows) // 2)
            start = int(generator.integers(0, len(windows) - length + 1))
            if model is None:
                model = load_encoder(config, encoder)
            return encode_windows(model, windows[start:start + length], settings.batch_size, encoder)[0]

        try:
            noisy[row.id] = _cached_augmented(row, "ssl-noisy-crop", encoder, settings, config, create)
        except (ImportError, RuntimeError) as exc:
            LOG.warning("Discovery uses cached audio feature perturbations because encoding is unavailable (%s)", exc)
            break
        except (OSError, ValueError):
            continue
    return noisy


def _event_features(
    manifest: pd.DataFrame, event_ids: list[str], config: ProjectConfig,
    embeddings: dict[Modality, MediaEmbeddings], augment: bool, *, augment_media: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    rng = np.random.default_rng(config.seed)
    views = [[], [], []]
    widths = [0, 0]
    present = np.zeros((len(event_ids), len(MODALITIES)), dtype=bool)
    for index, modality in enumerate(MODALITIES):
        vectors = embeddings[modality].vectors if modality in embeddings else {}
        rows = manifest.loc[manifest["modality"].eq(modality) & manifest["id"].isin(vectors)]
        groups = rows.groupby("event_id", sort=False)["id"].agg(list).to_dict()
        positions = [i for i, event in enumerate(event_ids) if event in groups]
        if not positions:
            continue
        present[positions, index] = True
        images = (_image_augmentations(rows, set(vectors), config, rng, augment_media=augment_media)
                  if augment and modality == "image" else {})
        noisy = (_noisy_audio(rows, embeddings[modality].encoder, config)
                 if augment and augment_media and modality == "audio" else {})
        raw = [[], [], []]
        for position in positions:
            base, a, b = [], [], []
            for record_id in groups[event_ids[position]]:
                windows = normalize(vectors[record_id].astype(float, copy=False))
                base.append(windows.mean(axis=0))
                if not augment:
                    continue
                for sample, target in enumerate((a, b)):
                    if modality == "image":
                        target.append(images.get(record_id, (windows[0], windows[0]))[sample])
                    elif sample == 1 and record_id in noisy:
                        target.append(normalize(noisy[record_id]).mean(axis=0))
                    else:
                        length = int(rng.integers(max(1, len(windows) // 2), len(windows) + 1))
                        start = int(rng.integers(0, len(windows) - length + 1))
                        crop = windows[start:start + length].mean(axis=0)
                        target.append(crop + rng.normal(0, 0.035 / np.sqrt(crop.size), crop.size))
            raw[0].append(np.mean(base, axis=0))
            if augment:
                raw[1].append(np.mean(a, axis=0))
                raw[2].append(np.mean(b, axis=0))
        data = np.asarray(raw[0])
        pca = fit_pca(data, config.clustering.pca_dims, config.seed) if len(data) > 1 and np.any(data.var(axis=0) > 1e-12) else None
        dims = pca.n_components_ if pca is not None else min(config.clustering.pca_dims, data.shape[1])
        widths[index] = dims
        for batches, items in zip(views, raw if augment else [raw[0]] * 3):
            matrix = np.zeros((len(event_ids), dims), dtype=float)
            points = pca.transform(items) if pca is not None else np.asarray(items)[:, :dims] - data.mean(axis=0)[:dims]
            matrix[positions] = normalize(points)
            batches.append(matrix)
    return (*[np.hstack(blocks) if blocks else np.empty((len(event_ids), 0)) for blocks in views], present, tuple(widths))


def contrastive_projection(
    base: np.ndarray, first: np.ndarray, second: np.ndarray, epochs: int, seed: int, widths: tuple[int, int],
) -> tuple[np.ndarray, tuple[int, int]]:
    """Train a linear projection with symmetric, in-batch contrastive cross-entropy."""
    if len(base) < 2:
        return base, widths
    rng = np.random.default_rng(seed)
    width = min(32, base.shape[1])
    weights = np.eye(base.shape[1]) if width == base.shape[1] else fit_pca(base, width, seed).components_.T.copy()
    if weights.shape[1] == 0:
        return base, widths
    temperature = 0.20
    for _ in range(epochs):
        indices = rng.permutation(len(base))
        for batch in np.array_split(indices, max(1, int(np.ceil(len(indices) / 64)))):
            if len(batch) < 2:
                continue
            a, b = first[batch], second[batch]
            u, v = a @ weights, b @ weights
            un = np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-8)
            vn = np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
            x, y = u / un, v / vn
            similarity = x @ y.T / temperature
            residual = (softmax(similarity, axis=1) + softmax(similarity, axis=0)
                        - 2 * np.eye(len(batch))) / (2 * len(batch) * temperature)
            dx, dy = residual @ y, residual.T @ x
            du = (dx - x * (dx * x).sum(axis=1, keepdims=True)) / un
            dv = (dy - y * (dy * y).sum(axis=1, keepdims=True)) / vn
            gradient = a.T @ du + b.T @ dv
            weights -= 0.05 * gradient / max(1.0, np.linalg.norm(gradient))
    # Preserve additive modality contributions so neighbors can compare only shared media.
    blocks, projected_widths = [], []
    start = 0
    for size in widths:
        if size:
            stop = start + size
            blocks.append(normalize(base[:, start:stop] @ weights[start:stop]))
            start = stop
        projected_widths.append(weights.shape[1] if size else 0)
    return np.hstack(blocks), tuple(projected_widths)


def _shared_cosine(left: np.ndarray, right: np.ndarray, audio_width: int) -> float:
    total, shared = 0.0, 0
    end = len(left) - 2
    for start, stop, mask in ((0, audio_width, end), (audio_width, end, end + 1)):
        if left[mask] and right[mask]:
            ab, aa, bb = 0.0, 0.0, 0.0
            for index in range(start, stop):
                ab += left[index] * right[index]
                aa += left[index] ** 2
                bb += right[index] ** 2
            if aa > 0 and bb > 0:
                total += max(0.0, 1.0 - ab / np.sqrt(aa * bb))
                shared += 1
    return total / shared if shared else 1.0


@lru_cache(maxsize=1)
def _umap_distance():
    from numba import njit

    return njit(cache=True)(_shared_cosine)


def _umap(vectors: np.ndarray, audio_width: int, config: ProjectConfig) -> np.ndarray:
    if len(vectors) < 4 or not np.any(vectors.var(axis=0) > 1e-12):
        coordinates = np.zeros((len(vectors), 2))
        if len(vectors) > 1 and np.any(vectors.var(axis=0) > 1e-12):
            pca = fit_pca(vectors, 2, config.seed)
            coordinates[:, :pca.n_components_] = pca.transform(vectors)
        return coordinates
    from umap import UMAP

    return UMAP(n_components=2, n_neighbors=min(config.clustering.n_neighbors, len(vectors) - 1),
                min_dist=config.clustering.min_dist, metric=_umap_distance(),
                metric_kwds={"audio_width": audio_width}, init="random",
                random_state=config.seed, n_jobs=1).fit_transform(vectors)


def _assign(coordinates: np.ndarray, minimum: int) -> tuple[np.ndarray, str]:
    if len(coordinates) < minimum or not np.any(coordinates.var(axis=0) > 1e-12):
        return np.full(len(coordinates), -1), "insufficient_geometry"
    labels = HDBSCAN(min_cluster_size=minimum, min_samples=min(minimum, len(coordinates) - 1)).fit_predict(coordinates)
    counts = Counter(labels[labels >= 0])
    giant = len(counts) == 1 and max(counts.values()) >= 0.85 * len(coordinates)
    if counts and not giant:
        return labels, "hdbscan"
    candidates = []
    for k in range(2, min(8, len(coordinates) // minimum) + 1):
        trial = AgglomerativeClustering(n_clusters=k).fit_predict(coordinates)
        retained = np.bincount(trial)[trial] >= minimum
        if len(set(trial[retained])) >= 2:
            score = silhouette_score(coordinates[retained], trial[retained], sample_size=2000, random_state=0)
            trial[~retained] = -1
            candidates.append((score * retained.mean(), trial))
    return (max(candidates, key=lambda trial: trial[0])[1] if candidates else labels), "agglomerative_fallback"


def artifact_reasons(
    rows: pd.DataFrame, predictions: dict[str, Prediction], config: ProjectConfig,
    audio_snr: dict[str, float] | None = None, image_sharpness: dict[str, float] | None = None,
) -> list[str]:
    """Flag repeated acquisition conditions by distinct event, independent of taxon labels."""
    n = rows["event_id"].nunique()
    if not n:
        return []
    counts: dict[str, set[str]] = {}
    for row in rows.to_dict("records"):
        event = row["event_id"]
        flags = list(row["quality_flags"])
        values = [f"source_file:{Path(row['path']).as_posix().casefold()}"]
        if row["site_id"] and "synthetic_site_metadata" not in flags:
            values.append(f"site:{row['site_id']}")
        if row.get("session_id") and pd.notna(row["session_id"]):
            values.append(f"session:{row['session_id']}")
        values.extend(flag for flag in flags if flag.startswith(("session:", "session_id:", "recording_session:",
                                                                 "esc50_source_clip:", "source_file:")))
        quality = predictions[event].quality if event in predictions else None
        if row["modality"] == "audio":
            snr = (audio_snr or {}).get(row["id"], quality.audio_snr_db if quality else None)
            if snr is not None and snr < config.audio.snr_floor_db:
                values.append("quality:low_snr")
        else:
            sharpness = (image_sharpness or {}).get(row["id"])
            if (sharpness is not None and sharpness <= 0.25) or (sharpness is None and quality
                    and quality.image_blur is not None and quality.image_blur <= 0.25):
                values.append("quality:high_blur")
        for value in values:
            counts.setdefault(value, set()).add(event)
    return sorted(reason for reason, events in counts.items() if len(events) / n >= config.clustering.artifact_fraction)


def _quality(config: ProjectConfig, name: str, column: str) -> dict[str, float]:
    path = config.paths.cache / "quality" / f"{name}.parquet"
    if not path.is_file():
        return {}
    frame = pd.read_parquet(path)
    if not {"id", column} <= set(frame):
        return {}
    if name == "audio":
        frame = frame.loc[frame["scope"].eq("recording")]
    return frame.dropna(subset=[column]).set_index("id")[column].to_dict()


def build_cluster(
    cluster_id: int, coordinates: pd.DataFrame, manifest: pd.DataFrame, predictions: dict[str, Prediction],
    config: ProjectConfig, audio_snr: dict[str, float], sharpness: dict[str, float],
) -> ClusterRecord:
    """Compute centroid, representatives, metadata and artifact checks for a membership set."""
    points = coordinates[["x", "y"]].to_numpy(dtype=float)
    centroid = points.mean(axis=0)
    members = coordinates["event_id"].tolist()
    rows = manifest.loc[manifest["event_id"].isin(members)]
    representatives = sorted(zip(np.sum((points - centroid) ** 2, axis=1), members))[:5]
    reasons = artifact_reasons(rows, predictions, config, audio_snr, sharpness)
    return ClusterRecord(cluster_id=cluster_id, size=len(members), member_event_ids=sorted(members),
                         centroid_2d=tuple(centroid), mean_novelty=float(np.mean(
                             [predictions[event].novelty_score for event in members])),
                         sites=sorted(rows["site_id"].dropna().unique()), habitats=sorted(rows["habitat"].dropna().unique()),
                         representative_ids=[event for _, event in representatives],
                         status="unnamed", name=None, environmental_artifact=bool(reasons), artifact_reasons=reasons)


def _metrics(features: np.ndarray, labels: np.ndarray, truth: list[str | None], seed: int,
             missed_truth: tuple[str, ...] = ()) -> dict:
    assigned = labels >= 0
    support = [i for i, label in enumerate(truth) if label is not None]
    groups = np.unique(labels[assigned])
    result = {"silhouette": None, "ari": None, "nmi": None, "purity": None,
              "cluster_count": len(groups), "heldout_cluster_count": None, "heldout_species_count": None,
              "assigned_events": int(assigned.sum()), "pool_events": len(labels),
              "heldout_events": len(support) + len(missed_truth)}
    if 1 < len(groups) < assigned.sum():
        result["silhouette"] = float(silhouette_score(features[assigned], labels[assigned], sample_size=2000,
                                                      random_state=seed))
    if not support and not missed_truth:
        return result
    actual = [truth[i] for i in support] + list(missed_truth)
    predicted = np.concatenate((labels[support], np.full(len(missed_truth), -1, dtype=int)))
    held_groups = set(predicted) - {-1}
    purity = sum(max(Counter(value for value, label in zip(actual, predicted) if label == group).values())
                 for group in held_groups) / len(actual)
    result.update(heldout_species_count=len(set(actual)), heldout_cluster_count=len(held_groups), purity=purity,
                  ari=float(adjusted_rand_score(actual, predicted)), nmi=float(normalized_mutual_info_score(actual, predicted)),
                  heldout_assigned=int((predicted >= 0).sum()))
    return result


def discover(
    predictions: list[Prediction], manifest: pd.DataFrame, config: ProjectConfig, *,
    embeddings: dict[Modality, MediaEmbeddings] | None = None, hidden_labels: dict[str, str] | None = None,
    compare_ssl: bool = False, excluded_events: frozenset[str] = frozenset(),
    augment_media: bool = True,
) -> Discovery:
    """Compare assignment geometry with and without the optional contrastive projection."""
    prior = {row.event_id: row for row in predictions}
    if len(prior) != len(predictions) or set(prior) != set(manifest["event_id"]):
        raise ValueError("Discovery requires one prediction for every event in its manifest")
    ids = sorted(prior)
    unlabeled = set(manifest.loc[manifest["split"].eq("unlabeled"), "event_id"])
    if embeddings is None:
        embeddings = {modality: load_embeddings(modality, manifest, config, refit_noise=bool(config.holdout_species))
                      for modality in MODALITIES if manifest["modality"].eq(modality).any()}
    use_ssl = config.clustering.use_ssl_projection
    truth = hidden_labels or {}
    runs = {}
    with threadpool_limits(limits=2):
        base, a, b, present, widths = _event_features(manifest, ids, config, embeddings, compare_ssl or use_ssl,
                                                       augment_media=augment_media)
        available = present.any(axis=1)
        pool = np.array([event not in excluded_events and prior[event].state is not State.NOISE
                         and not prior[event].explanation_inputs.human_confirmed
                         and prior[event].explanation != "human_confirmed"
                         and (prior[event].state in (State.NOVEL, State.AMBIGUOUS) or event in unlabeled)
                         for event in ids], dtype=bool) & available
        pool_truth = [truth.get(event) for event, include in zip(ids, pool) if include]
        missed_truth = tuple(truth[event] for event, include in zip(ids, pool) if not include and event in truth)
        for ssl in ((False, True) if compare_ssl else (use_ssl,)):
            features, projected = (contrastive_projection(base[available], a[available], b[available],
                                                          config.clustering.ssl_epochs, config.seed, widths)
                                   if ssl else (base[available], widths))
            positions = np.full((len(ids), 2), np.nan)
            if available.any():
                positions[available] = _umap(np.column_stack((features, present[available])), projected[0], config)
            if pool.any() and np.any(base[pool].var(axis=0) > 1e-12):
                assignment, method = _assign(positions[pool], config.thresholds.cluster_min_size)
            else:
                assignment, method = np.full(int(pool.sum()), -1), "insufficient_geometry"
            if ssl == use_ssl:
                chosen_positions, chosen_labels = positions, assignment
            metrics = _metrics(base[pool], assignment, pool_truth, config.seed, missed_truth)
            pool_ids = np.asarray(ids)[pool]
            noise_profiles = _quality(config, "audio", "snr_db")
            sharpness = _quality(config, "image", "blur")
            artifact_flags = [bool(artifact_reasons(manifest.loc[manifest["event_id"].isin(pool_ids[assignment == label])],
                                                    prior, config, noise_profiles, sharpness))
                              for label in sorted(set(assignment) - {-1})]
            runs["with_ssl" if ssl else "without_ssl"] = {
                **metrics, "method": method, "heldout_total_events": len(truth),
                "heldout_species_count": len(set(truth.values())) if truth else None,
                "environmental_artifact_fraction": float(np.mean(artifact_flags)) if artifact_flags else None,
            }
    assignments = np.full(len(ids), -1)
    assignments[pool] = chosen_labels
    coords = pd.DataFrame({"event_id": ids, "x": chosen_positions[:, 0], "y": chosen_positions[:, 1],
                           "has_audio": present[:, 0], "has_image": present[:, 1],
                           "state": [prior[event].state.value for event in ids], "cluster_id": assignments})
    snr, sharpness = _quality(config, "audio", "snr_db"), _quality(config, "image", "blur")
    clusters = [build_cluster(int(label), group, manifest, prior, config, snr, sharpness)
                for label, group in coords.loc[coords["cluster_id"].ge(0)].groupby("cluster_id")]
    linked = dict(zip(ids, assignments))
    return Discovery([row.model_copy(update={"cluster_id": int(linked[row.event_id])}) for row in predictions],
                     clusters, coords, runs)


def save_coordinates(coordinates: pd.DataFrame, path: Path) -> None:
    axes = coordinates[["x", "y"]].to_numpy(dtype=float)
    missing = np.isnan(axes)
    if (not coordinates["event_id"].is_unique or np.any(missing[:, 0] != missing[:, 1])
            or np.isinf(axes).any()):
        raise ValueError("Coordinate records require unique events and paired finite or missing coordinates")
    table = pa.Table.from_pandas(coordinates, schema=COORDINATE_SCHEMA, preserve_index=False)
    atomic_write(path, lambda temporary: pq.write_table(table, temporary))


def cluster_events(
    predictions: list[Prediction], manifest: pd.DataFrame, config: ProjectConfig,
) -> tuple[list[Prediction], list[ClusterRecord]]:
    """Link discovery candidates and publish dashboard coordinates for all events."""
    archive_path = config.paths.outputs / "clusters.json"
    archive = []
    prior_ids = {}
    next_id = 0
    if archive_path.is_file():
        data = json.loads(archive_path.read_text(encoding="utf-8"))
        if not data.get("stub"):
            previous = [ClusterRecord.model_validate(item) for item in data["clusters"]]
            roster = set(manifest["event_id"])
            archive = [item for item in previous if item.status != "unnamed" and set(item.member_event_ids) <= roster]
            next_id = max((item.cluster_id for item in previous), default=-1) + 1
            prior_ids = {frozenset(item.member_event_ids): item.cluster_id for item in previous if item.status == "unnamed"}
    excluded = frozenset(event for item in archive for event in item.member_event_ids)
    result = discover(predictions, manifest, config, excluded_events=excluded)
    ids = {-1: -1}
    for item in result.clusters:
        old_id = prior_ids.get(frozenset(item.member_event_ids))
        ids[item.cluster_id] = next_id if old_id is None else old_id
        next_id += old_id is None
        item.cluster_id = ids[item.cluster_id]
    result.predictions = [item.model_copy(update={"cluster_id": ids[item.cluster_id]}) for item in result.predictions]
    result.coordinates["cluster_id"] = result.coordinates["cluster_id"].map(ids)
    save_coordinates(result.coordinates, config.paths.outputs / "embedding_2d.parquet")
    return result.predictions, [*archive, *result.clusters]
