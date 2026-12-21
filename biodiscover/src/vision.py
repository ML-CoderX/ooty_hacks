"""Cache frozen CLIP image features and publish camera-trap quality and evidence."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter
from typing import Any

from filelock import FileLock
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

from .adaption_knowledge import trusted_export_facts
from .config import ROOT, ProjectConfig, get_config
from .logging_utils import configure_logging, get_logger
from .schema import ImageBox, ManifestRow, atomic_write, is_noise_label, save_json, validate_manifest
from .vision_signal import TILE_BOXES, blur_score, image_views, load_image, pixel_quality
from .vision_signal import degrade_image as degrade_image

LOG = get_logger(__name__)
ARCH, WEIGHTS = "ViT-B-32", "laion2b_s34b_b79k"
BIOCLIP = "hf-hub:imageomics/bioclip"
DIMENSION = 512
CACHE_VERSION = 2
PIXEL_COLUMNS = ("laplacian_variance", "brightness", "contrast", "overexposure_ratio", "central_low_texture")
PROMPTS = ("an empty forest scene with no animal", "a camera trap photograph of empty habitat",
           "a photo of a wild animal", "a camera trap photograph showing a wild animal")
_BOX_TYPE = pa.struct([
    ("record_id", pa.string()), ("xyxy", pa.list_(pa.float64())), ("label", pa.string()),
    ("score", pa.float64()), ("x", pa.float64()), ("y", pa.float64()), ("w", pa.float64()), ("h", pa.float64()),
])
QUALITY_SCHEMA = pa.schema([
    ("id", pa.string()), ("event_id", pa.string()), ("split", pa.string()), ("source_dataset", pa.string()),
    ("status", pa.string()), ("encoder", pa.string()), ("quality_flags", pa.list_(pa.string())),
    *((name, pa.float64()) for name in PIXEL_COLUMNS),
    ("blur", pa.float64()), ("patch_inconsistency", pa.float64()), ("occlusion", pa.float64()),
    ("zero_shot_p_animal", pa.float64()), ("p_animal", pa.float64()), ("p_empty", pa.float64()),
    ("empty_scoring", pa.string()),
    ("is_empty", pa.float64()), ("multiple_animals", pa.bool_()),
    ("tile_max_similarity", pa.map_(pa.string(), pa.float64())),
    ("evidence", pa.struct([("image_boxes", pa.list_(_BOX_TYPE))])),
])


def unit(vector: np.ndarray) -> np.ndarray:
    """Normalize a finite nonzero embedding."""
    value = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(value)
    if value.ndim != 1 or not np.isfinite(value).all() or norm == 0:
        raise ValueError("Expected a finite nonzero one-dimensional embedding")
    return value / norm


def _model_choices(name: str) -> tuple[str, str | None]:
    if name == "openclip-vit-b-32":
        return ARCH, WEIGHTS
    if name in ("bioclip", BIOCLIP):
        return BIOCLIP, None
    raise ValueError(f"Unknown vision encoder {name!r}; choose openclip-vit-b-32 or bioclip")


def _checkpoint(config: ProjectConfig) -> Path | None:
    path = config.vision.checkpoint
    return (ROOT / path).resolve() if path is not None else None


def image_encoder_id(config: ProjectConfig) -> str:
    """Identify the active feature space, including local checkpoint overrides."""
    architecture, weights = _model_choices(config.models.vision)
    checkpoint = _checkpoint(config)
    if checkpoint is None:
        return f"{architecture}:{weights}" if weights else architecture
    if architecture == BIOCLIP:
        raise ValueError("A local VisionSettings.checkpoint is supported for LAION; use the Hugging Face cache for BioCLIP")
    stat = checkpoint.stat()
    identity = hashlib.sha256(f"{checkpoint}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()
    return f"{architecture}:local:{identity}"


@lru_cache(maxsize=1)
def _encoder(architecture: str, weights: str | None, checkpoint: Path | None, key: str) -> tuple[Any, Any, Any]:
    import torch
    import open_clip

    device = "cuda" if torch.cuda.is_available() else "cpu"
    preprocess_override = {}
    if checkpoint is not None:
        native = open_clip.get_pretrained_cfg(architecture, weights)
        preprocess_override = {f"image_{name}": native[name] for name in
                               ("mean", "std", "interpolation", "resize_mode") if name in native}
    model, _, preprocess = open_clip.create_model_and_transforms(
        architecture, pretrained=str(checkpoint) if checkpoint else weights, device=device, **preprocess_override,
    )
    return model.eval(), preprocess, open_clip.get_tokenizer(architecture)


def _get_encoder(config: ProjectConfig) -> tuple[Any, Any, Any]:
    architecture, weights = _model_choices(config.models.vision)
    return _encoder(architecture, weights, _checkpoint(config), image_encoder_id(config))


def encode_images(images: Sequence[Image.Image], config: ProjectConfig) -> np.ndarray:
    """Batch full images or crops on the encoder's device and return L2 unit vectors."""
    if not images:
        return np.empty((0, DIMENSION), dtype=np.float32)
    import torch

    model, preprocess, _ = _get_encoder(config)
    device = next(model.parameters()).device
    # The host may expose many cores while granting only a few CPU time slices.
    if device.type == "cpu" and torch.get_num_threads() > 4:
        torch.set_num_threads(4)
    vectors = []
    with torch.inference_mode():
        for i in range(0, len(images), config.vision.batch_size):
            pixels = torch.stack([preprocess(image) for image in images[i:i + config.vision.batch_size]])
            vectors.extend(model.encode_image(pixels.to(device)).float().cpu().numpy())
    result = np.stack([unit(vector) for vector in vectors]).astype(np.float32)
    if result.shape != (len(images), DIMENSION):
        raise ValueError(f"Expected {DIMENSION}-dimensional CLIP vectors, found {result.shape}")
    return result


def _text_vectors(prompts: Sequence[str], config: ProjectConfig) -> np.ndarray:
    identity = image_encoder_id(config)
    digest = hashlib.sha256(json.dumps([CACHE_VERSION, identity, *prompts]).encode()).hexdigest()
    path = config.paths.embeddings / "image" / "_text" / f"{digest}.npy"
    try:
        cache = np.load(path, allow_pickle=False)
        if cache.shape == (len(prompts), DIMENSION) and np.isfinite(cache).all():
            return cache
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as exc:
        LOG.warning("Ignoring invalid CLIP text cache (%s)", exc)

    import torch

    model, _, tokenize = _get_encoder(config)
    device = next(model.parameters()).device
    with torch.inference_mode():
        features = model.encode_text(tokenize(list(prompts)).to(device)).float().cpu().numpy()
    vectors = np.stack([unit(item) for item in features]).astype(np.float32)
    atomic_write(path, lambda temporary: np.save(temporary, vectors, allow_pickle=False))
    return vectors


def adaption_text_vectors(config: ProjectConfig, classes: set[str]) -> dict[str, np.ndarray]:
    """Encode one source-backed visual description per train class in the same space."""
    if not config.adaption.enabled or config.adaption.blend_weight == 0:
        return {}
    descriptions = {
        fact["species"]: fact["value"] for fact in trusted_export_facts(config)
        if fact.get("field") == "visual_description" and fact.get("species") in classes
        and fact.get("verified") is False and isinstance(fact.get("value"), str) and fact["value"].strip()
    }
    labels = sorted(descriptions)
    if not labels:
        return {}
    return dict(zip(labels, _text_vectors([descriptions[label] for label in labels], config)))


def manifest_images(config: ProjectConfig, subset: pd.DataFrame | None = None) -> list[ManifestRow]:
    """Read validated image rows from the manifest or an already loaded manifest subset."""
    frame = pd.read_parquet(config.paths.manifest) if subset is None else subset
    if frame.empty and subset is not None:
        return []
    rows = [row for row in validate_manifest(frame) if row.modality == "image"]
    ids = [row.id.casefold() for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Image IDs must be distinct even on case-insensitive filesystems")
    return rows


def image_manifest_digest(rows: list[ManifestRow]) -> str:
    """Identify the image roster and label splits used for a quality table."""
    roster = sorted((row.id, row.event_id, row.path, row.label, row.split, row.source_dataset) for row in rows)
    return hashlib.sha256(json.dumps(roster).encode()).hexdigest()


def _cache_paths(record_id: str, config: ProjectConfig) -> tuple[Path, Path, Path]:
    if not re.fullmatch(r"[A-Za-z0-9_-](?:[A-Za-z0-9_.-]*[A-Za-z0-9_-])?", record_id):
        raise ValueError(f"Invalid record ID for image cache: {record_id!r}")
    root = config.paths.embeddings / "image"
    return (root / f"{record_id}.npy", root / "_views" / f"{record_id}.npy",
            root / "_meta" / f"{record_id}.json")


def _load_cache(record_id: str, config: ProjectConfig, encoder: str) -> tuple[np.ndarray, np.ndarray, dict] | None:
    aggregate_path, views_path, meta_path = _cache_paths(record_id, config)
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["version"] != CACHE_VERSION or meta["encoder"] != encoder:
            return None
        source = Path(meta["path"])
        stat = source.stat()
        if [stat.st_size, stat.st_mtime_ns] != meta["source_stat"]:
            return None
        aggregate = np.load(aggregate_path, allow_pickle=False)
        views = np.load(views_path, allow_pickle=False)
        if aggregate.shape != (2 * DIMENSION,) or views.shape != (6, DIMENSION):
            raise ValueError("Unexpected aggregate or crop shape")
        if not np.isfinite(aggregate).all() or not np.isfinite(views).all():
            raise ValueError("Non-finite image embedding")
        return aggregate, views, meta
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        LOG.warning("Ignoring invalid image cache for %s (%s)", record_id, exc)
        return None


def load_image_vector(record_id: str, config: ProjectConfig) -> np.ndarray | None:
    """Read the normalized full-image half for existing CLIP-space consumers."""
    cache = _load_cache(record_id, config, image_encoder_id(config))
    return unit(cache[0][:DIMENSION]) if cache is not None else None


def load_image_views(record_id: str, config: ProjectConfig) -> np.ndarray | None:
    """Return cached full, centre and tile embeddings in their original order."""
    cache = _load_cache(record_id, config, image_encoder_id(config))
    return cache[1] if cache is not None else None


def _save_cache(row: ManifestRow, config: ProjectConfig, encoder: str, path: Path, source_stat: list[int],
                vectors: np.ndarray, pixels: dict[str, float]) -> np.ndarray:
    aggregate_path, views_path, meta_path = _cache_paths(row.id, config)
    aggregate = np.concatenate((vectors[0], vectors[2:].mean(axis=0))).astype(np.float32)
    meta_path.unlink(missing_ok=True)
    atomic_write(aggregate_path, lambda temporary: np.save(temporary, aggregate, allow_pickle=False))
    atomic_write(views_path, lambda temporary: np.save(temporary, vectors, allow_pickle=False))
    save_json(meta_path, {"version": CACHE_VERSION, "encoder": encoder,
                          "path": str(path), "source_stat": source_stat,
                          "pixel_config": _pixel_config(config), "pixels": pixels})
    return aggregate


def image_truth(label: str | None) -> int | None:
    """Map labeled animal and background frames to binary evaluation targets."""
    if label is None:
        return None
    label = label.strip().casefold()
    return int(not (is_noise_label(label) or label in {"empty", "background", "empty frame", "no animal"}))


def tile_evidence(record_id: str, tiles: np.ndarray, class_vectors: dict[str, np.ndarray],
                  config: ProjectConfig) -> tuple[dict[str, float], list[ImageBox]]:
    """Return per-class maximum tile cosine and high-confidence tile boxes."""
    labels = sorted(class_vectors)
    if not labels:
        return {}, []
    similarities = np.clip(tiles @ np.stack([unit(class_vectors[label]) for label in labels]).T, -1, 1)
    maximum = dict(zip(labels, (float(score) for score in similarities.max(axis=0))))
    if len(labels) < 2:
        return maximum, []
    probabilities = softmax(config.vision.tile_logit_scale * similarities, axis=1)
    boxes = []
    for bounds, probs in zip(TILE_BOXES, probabilities):
        index = int(np.argmax(probs))
        if probs[index] >= config.vision.tile_probability:
            x, y, right, bottom = bounds
            boxes.append(ImageBox(record_id=record_id, xyxy=bounds, x=x, y=y, w=right - x, h=bottom - y,
                                  label=labels[index], score=float(probs[index])))
    return maximum, boxes


def image_occlusion(pixels: dict[str, float], full: np.ndarray | None, centre: np.ndarray | None,
                    config: ProjectConfig) -> tuple[float, float | None]:
    """Combine loss of centre texture with half the centre to full cosine distance."""
    texture = pixels["central_low_texture"]
    if full is None or centre is None:
        return texture, None
    distance = float(np.clip(1 - full @ centre, 0, 2))
    weight = config.vision.occlusion_embedding_weight
    return (1 - weight) * texture + weight * distance / 2, distance


def _pixel_config(config: ProjectConfig) -> list:
    settings = config.vision
    return [settings.image_size_px, settings.edge_threshold, settings.low_texture_density]


def _score_images(rows: list[ManifestRow], views: dict[str, np.ndarray], quality: dict, config: ProjectConfig) -> None:
    if not views:
        return
    usable = [row for row in rows if row.id in views]
    full = np.stack([views[row.id][0] for row in usable])
    prompts = _text_vectors(PROMPTS, config)
    prototypes = np.stack([unit(prompts[:2].mean(axis=0)), unit(prompts[2:].mean(axis=0))])
    prompt_probs = softmax(20 * (full @ prototypes.T), axis=1)[:, 1]
    has_real = any(not row.source_dataset.startswith(("fixture:", "stub_")) for row in usable)
    targets = [image_truth(row.label) for row in usable]
    train = [i for i, row in enumerate(usable) if row.split == "train" and targets[i] is not None
             and (not has_real or not row.source_dataset.startswith(("fixture:", "stub_")))]
    classes: dict[str, list[np.ndarray]] = {}
    for i in train:
        label = usable[i].label
        if targets[i] == 1 and label not in config.holdout_species:
            classes.setdefault(label, []).append(full[i])
    class_vectors = {label: np.mean(vectors, axis=0) for label, vectors in classes.items()}

    all_probs = prompt_probs
    scoring = "zero_shot"
    if len({targets[i] for i in train}) == 2:
        head = LogisticRegression(class_weight="balanced", random_state=config.seed)
        head.fit(full[train], [targets[i] for i in train])
        weight = config.vision.empty_prompt_weight
        all_probs = weight * prompt_probs + (1 - weight) * head.predict_proba(full)[:, 1]
        scoring = "hybrid"
    else:
        LOG.info("Empty-frame scoring uses CLIP prompts because train has fewer than two labeled classes")

    for row, prompt_prob, p_animal in zip(usable, prompt_probs, all_probs):
        p_empty = float(1 - p_animal)
        noise = p_empty >= config.vision.empty_threshold
        similarities, boxes = tile_evidence(row.id, views[row.id][2:], class_vectors, config)
        if noise:
            quality[row.id]["quality_flags"].append("image_noise")
            boxes = []
        quality[row.id].update({
            "zero_shot_p_animal": float(prompt_prob), "p_animal": float(p_animal), "p_empty": p_empty,
            "is_empty": p_empty, "empty_scoring": scoring,
            "multiple_animals": len({box.label for box in boxes}) > 1,
            "tile_max_similarity": list(similarities.items()),
            "evidence": {"image_boxes": [box.model_dump(mode="json", exclude_none=True) for box in boxes]},
        })


def _process(rows: list[ManifestRow], config: ProjectConfig,
             quality_only: bool) -> tuple[list[str], np.ndarray]:
    start = perf_counter()
    encoder = None if quality_only else image_encoder_id(config)
    root = config.paths.cache / "quality"
    root.mkdir(parents=True, exist_ok=True)
    aggregates: dict[str, np.ndarray] = {}
    views: dict[str, np.ndarray] = {}
    quality: dict[str, dict] = {}
    pending: list[tuple[ManifestRow, Path, list[int], Image.Image]] = []
    hits = 0

    def flush() -> None:
        assert encoder is not None
        batch = encode_images([crop for *_, image in pending for crop in image_views(image)], config)
        for i, (row, path, signature, _) in enumerate(pending):
            vectors = batch[i * 6:(i + 1) * 6]
            pixels = {name: quality[row.id][name] for name in PIXEL_COLUMNS}
            aggregates[row.id] = _save_cache(row, config, encoder, path, signature, vectors, pixels)
            views[row.id] = vectors
        pending.clear()

    with FileLock(str(root / "image.parquet.lock"), timeout=60):
        for row in rows:
            path = (ROOT / row.path).resolve()
            flags = sorted(set(row.quality_flags) - {"image_noise"})
            item = quality[row.id] = {"id": row.id, "event_id": row.event_id, "split": row.split,
                                      "source_dataset": row.source_dataset, "encoder": encoder, "quality_flags": flags}
            cached = _load_cache(row.id, config, encoder) if encoder else None
            if cached is not None and cached[2]["path"] != str(path):
                cached = None
            if cached is not None and cached[2].get("pixel_config") == _pixel_config(config):
                item.update(status="ok", **cached[2]["pixels"])
                aggregates[row.id], views[row.id], _ = cached
                hits += 1
                continue
            try:
                stat = path.stat()
                signature = [stat.st_size, stat.st_mtime_ns]
                image = load_image(path)
                item.update(pixel_quality(image, config.vision))
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                code = "missing_file" if isinstance(exc, FileNotFoundError) else "corrupt_media"
                item.update(status=code, quality_flags=sorted(set([*flags, code])))
                LOG.warning("Skipping image %s (%s): %s", row.id, code, exc)
                continue
            item["status"] = "ok"
            if cached is not None:
                aggregates[row.id], views[row.id], _ = cached
                pixels = {name: item[name] for name in PIXEL_COLUMNS}
                save_json(_cache_paths(row.id, config)[2], {**cached[2], "pixel_config": _pixel_config(config),
                                                          "pixels": pixels})
                hits += 1
            elif not quality_only:
                pending.append((row, path, signature, image))
                if len(pending) * 6 >= config.vision.batch_size:
                    flush()
        if pending:
            flush()
        reference = np.sort([row["laplacian_variance"] for row in quality.values() if row["status"] == "ok"])
        for record_id, item in quality.items():
            if item["status"] == "ok":
                vectors = views.get(record_id)
                full, centre = (vectors[0], vectors[1]) if vectors is not None else (None, None)
                item["blur"] = blur_score(item["laplacian_variance"], reference)
                item["occlusion"], item["patch_inconsistency"] = image_occlusion(item, full, centre, config)
        _score_images(rows, views, quality, config)
        table = pa.Table.from_pylist(list(quality.values()), schema=QUALITY_SCHEMA)
        table = table.replace_schema_metadata({b"image_manifest_sha256": image_manifest_digest(rows).encode()})
        atomic_write(root / "image.parquet", lambda temporary: pq.write_table(table, temporary))
    ids = [row.id for row in rows if row.id in aggregates]
    if quality_only:
        LOG.info("Measured image quality for %d/%d images", len(reference), len(rows))
    else:
        LOG.info("Image embedding cache hits %d/%d (%.1f%%), %.2f s", hits, len(ids),
                 100 * hits / len(ids) if ids else 0, perf_counter() - start)
    return ids, (np.stack([aggregates[record_id] for record_id in ids]) if ids
                 else np.empty((0, 2 * DIMENSION), dtype=np.float32))


def embed_images(manifest_subset: pd.DataFrame | None = None,
                 config: ProjectConfig | None = None) -> tuple[list[str], np.ndarray]:
    """Return manifest image IDs and concatenated full + mean-tile CLIP vectors."""
    config = config or get_config()
    return _process(manifest_images(config, manifest_subset), config, quality_only=False)


def measure_image_quality(config: ProjectConfig) -> None:
    """Publish pixel-only image quality independently of the embedding runtime."""
    _process(manifest_images(config), config, quality_only=True)


def main() -> None:
    """Populate the image cache or measure pixel-only quality for the manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality-only", action="store_true")
    args = parser.parse_args()
    configure_logging()
    config = get_config()
    if args.quality_only:
        measure_image_quality(config)
    else:
        embed_images(config=config)


if __name__ == "__main__":
    main()
