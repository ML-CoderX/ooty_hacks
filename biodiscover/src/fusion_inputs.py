"""Collect calibrated modality signals and score validation-only media degradation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from PIL import Image

from . import audio, noise, vision
from .audio_model import load_encoder
from .audio_signal import audio_quality, iter_windows, load_audio
from .config import ROOT, ProjectConfig
from .fusion import MODALITIES, ModalitySignal, Reliability, ReliabilityExample, fit_reliability, ranked
from .logging_utils import get_logger
from .schema import Evidence, ImageFrameEvidence, ManifestRow, Modality, NoveltyEvidence, Quality, State, atomic_write, save_json, validate_manifest
from .vision_signal import blur_score, image_views, load_image, pixel_quality

if TYPE_CHECKING:
    from .classify import MediaEmbeddings, SpeciesHead
    from .novelty import OpenSetGate

LOG = get_logger(__name__)
AUDIO_FEATURES = ("audio_snr_db", "audio_biological_fraction")
IMAGE_FEATURES = ("image_blur", "image_occlusion", "image_brightness")


@dataclass(frozen=True)
class Observation:
    """One manifest media record and its quality and open-set evidence."""

    row: ManifestRow
    signal: ModalitySignal
    quality: Quality
    evidence: Evidence = field(default_factory=lambda: Evidence(audio_segments=[], image_boxes=[]))
    novelty_gate: NoveltyEvidence | None = None
    image_animal_probability: float | None = None
    image_frame: ImageFrameEvidence | None = None


def _by_id(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    table = pd.read_parquet(path)
    if "scope" in table.columns:
        table = table[table["scope"] == "recording"]
    return {row["id"]: row for row in table.to_dict("records")}


def _number(value):
    return float(value) if value is not None and np.isfinite(value) else None


def _blur_reference(rows: Sequence[ManifestRow], quality: dict[str, dict]) -> np.ndarray:
    lookup = (quality.get(row.id, {}).get("laplacian_variance") for row in rows if row.split in ("train", "val"))
    return np.sort([value for value in lookup if _number(value) is not None])


def _valid_image_quality(rows: Sequence[ManifestRow], config: ProjectConfig) -> dict[str, dict]:
    from .vision import image_manifest_digest

    path = config.paths.cache / "quality" / "image.parquet"
    if not path.is_file():
        return {}
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    key = (table.schema.metadata or {}).get(b"image_manifest_sha256")
    if key != image_manifest_digest([row for row in rows if row.modality == "image"]).encode():
        LOG.warning("Ignoring image quality from a different manifest roster")
        return {}
    return {row["id"]: row for row in table.to_pylist()}


def collect_observations(
    manifest: pd.DataFrame, config: ProjectConfig, *,
    fitted: dict[Modality, tuple[SpeciesHead, OpenSetGate, MediaEmbeddings]] | None = None,
    adaptive: bool = True,
                         ) -> tuple[list[Observation], dict[Modality, SpeciesHead]]:
    """Join cached features, modality heads, novelty gates and upstream quality by media ID."""
    from .classify import load_embeddings, load_head
    from .novelty import load_gate

    rows = validate_manifest(manifest)
    audio_quality_rows = _by_id(audio.quality_path(config))
    image_quality_rows = _valid_image_quality(rows, config)
    audio_evidence_path = config.paths.outputs / "audio_evidence.json"
    audio_evidence = ({item["id"]: item for item in json.loads(audio_evidence_path.read_text(encoding="utf-8"))
                       .get("recordings", [])} if audio_evidence_path.is_file() else {})
    reference = _blur_reference(rows, image_quality_rows)
    results, heads = [], {}
    for modality in MODALITIES:
        selected = [row for row in rows if row.modality == modality]
        if not selected:
            continue
        ids = [row.id for row in selected]
        if fitted is None:
            if not (config.paths.models / f"{modality}_head.joblib").is_file():
                continue
            try:
                gate = load_gate(modality, config)
            except FileNotFoundError as exc:
                LOG.warning("Adaptive fusion has no %s gate. Train it before using that modality (%s)", modality, exc)
                continue
            head = load_head(modality, config)
            cache = load_embeddings(modality, manifest, config, ids=ids, refit_noise=bool(config.holdout_species))
        elif modality in fitted:
            head, gate, cache = fitted[modality]
        else:
            continue
        heads[modality] = head
        probs, decisions = gate.assess(head, cache, ids, config)
        if not adaptive:
            decisions = gate.decisions(probs, decisions, cache.noise_ids, config, adaptive=False)
        for row in selected:
            decision = decisions.loc[row.id]
            if pd.isna(decision["state"]):
                continue
            animal_probability = None
            image_frame = None
            if modality == "audio":
                raw = audio_quality_rows.get(row.id, {})
                summary = audio_evidence.get(row.id, {}) if not config.holdout_species else {}
                quality = Quality(audio_snr_db=_number(raw.get("snr_db")), image_blur=None, image_occlusion=None,
                                  audio_biological_fraction=_number(cache.biological_fractions.get(row.id)))
                examples = summary.get("evidence") or {}
            else:
                raw = image_quality_rows.get(row.id, {})
                if raw.get("encoder") != head.encoder:
                    raw = {}
                variance = _number(raw.get("laplacian_variance"))
                sharpness = blur_score(variance, reference) if variance is not None and len(reference) else None
                quality = Quality(audio_snr_db=None, image_blur=sharpness, image_occlusion=_number(raw.get("occlusion")),
                                  image_brightness=_number(raw.get("brightness")))
                examples = raw.get("evidence") or {}
                animal_probability = _number(raw.get("zero_shot_p_animal" if config.holdout_species else "p_animal"))
                image_frame = ImageFrameEvidence(
                    record_id=row.id, animal_probability=animal_probability, blur=quality.image_blur,
                    occlusion=quality.image_occlusion,
                    empty=(row.id in cache.noise_ids) if animal_probability is not None or row.id in cache.noise_ids else None,
                )
            evidence = Evidence(audio_segments=examples.get("audio_segments", []),
                                image_boxes=examples.get("image_boxes", []))
            score = _number(decision["novelty_score"])
            gate_evidence = None
            if score is not None and isinstance(decision["predicted_class"], str):
                gate_evidence = NoveltyEvidence(
                    record_id=row.id, modality=modality, candidate_class=decision["predicted_class"],
                    score=score, threshold=decision["threshold"], reason_code=decision["reason_code"],
                    knn_distance=_number(decision["knn_cosine"]),
                )
            results.append(Observation(
                row, ModalitySignal(probs.loc[row.id].dropna().to_dict(),
                                    score or 0.0, State(decision["state"])), quality, evidence, gate_evidence,
                animal_probability, image_frame,
            ))
    return results, heads


def dropout_assignments(event_ids: Sequence[str], seed: int, audio_fraction: float, image_fraction: float
                        ) -> dict[str, Modality]:
    """Sample disjoint drop arms with approximately the requested fraction of paired events."""
    ids = sorted(set(event_ids))
    generator = np.random.default_rng(seed)
    generator.shuffle(ids)
    audio_n = min(len(ids), round(audio_fraction * len(ids)))
    image_n = min(len(ids) - audio_n, round(image_fraction * len(ids)))
    return {event: modality for modality, events in (("audio", ids[:audio_n]),
            ("image", ids[audio_n:audio_n + image_n])) for event in events}


def _cached_augmented(row: ManifestRow, variant: str, encoder: str, settings: object,
                      config: ProjectConfig, create) -> np.ndarray:
    source = (ROOT / row.path).resolve()
    stat = source.stat()
    key = hashlib.sha256(repr((row.id, source, stat.st_size, stat.st_mtime_ns, variant, encoder, config.seed,
                               settings)).encode()).hexdigest()
    path = config.paths.embeddings / "fusion_augmented" / f"{key}.npy"
    if path.is_file():
        return np.load(path, allow_pickle=False)
    vectors = create()
    atomic_write(path, lambda temporary: np.save(temporary, vectors, allow_pickle=False))
    return vectors


def _augment_audio(row: ManifestRow, head: SpeciesHead, index: int, config: ProjectConfig, *,
                   encoder_loader=None) -> tuple[Quality, np.ndarray]:
    level = (20, 10, 5)[index % 3]
    wave, _ = load_audio(ROOT / row.path)
    degraded = noise.white_noise(wave, level, np.random.default_rng(config.seed + index))
    settings = config.audio
    windows = list(iter_windows(degraded, settings))
    vectors = _cached_augmented(
        row, f"white-noise-{level}-{index}", head.encoder, settings, config,
        lambda: audio.encode_windows(encoder_loader() if encoder_loader else load_encoder(config, head.encoder),
                                     [window for _, _, window in windows],
                                     settings.batch_size, head.encoder)[0],
    )
    noise_path = config.paths.heads / "audio_noise.json"
    noise_head = noise.NoiseHead.load(noise_path) if noise_path.is_file() and not config.holdout_species else None
    if noise_head is not None and noise_head.encoder == head.encoder:
        biological = noise_head.predict(vectors) >= 0.5
    else:
        metrics = [audio_quality(degraded[start:end], settings) for start, end, _ in windows]
        biological = np.array([item["silence_ratio"] < 1 and "possible_wind_or_rain" not in noise.rule_flags(item, config)
                               for item in metrics])
    quality = Quality(audio_snr_db=audio_quality(degraded, settings)["snr_db"],
                      audio_biological_fraction=float(biological.mean()), image_blur=None, image_occlusion=None)
    selected = vectors[biological] if quality.audio_biological_fraction >= config.thresholds.biological_signal else vectors[:0]
    return quality, selected


def _augment_image(row: ManifestRow, head: SpeciesHead, index: int, reference: np.ndarray,
                   config: ProjectConfig) -> tuple[Quality, np.ndarray]:
    kind = ("blur", "occlusion", "brightness")[index % 3]
    level = 1 + (index // 3) % 3
    image = vision.degrade_image(load_image(ROOT / row.path), kind, level, seed=config.seed + index)
    vectors = _cached_augmented(row, f"{kind}-{level}-{index}", head.encoder, config.vision, config,
                                lambda: vision.encode_images(image_views(image)[:2], config))
    pixels = pixel_quality(image, config.vision)
    occlusion, _ = vision.image_occlusion(pixels, *vectors, config)
    quality = Quality(audio_snr_db=None, image_blur=blur_score(pixels["laplacian_variance"], reference)
                      if len(reference) else None, image_occlusion=occlusion, image_brightness=pixels["brightness"])
    return quality, vectors[:1]


def validation_examples(observations: Sequence[Observation], heads: dict[Modality, SpeciesHead], manifest: pd.DataFrame,
                        config: ProjectConfig, *, augment: bool = True) -> list[ReliabilityExample]:
    """Label clean and degraded validation quality by actual calibrated-head correctness."""
    from .classify import MediaEmbeddings

    held_events = set(manifest.loc[manifest["label"].isin(config.holdout_species), "event_id"])
    clean = [obs for obs in observations if obs.row.split == "val" and obs.row.event_id not in held_events
             and obs.row.label in heads[obs.row.modality].classes and obs.signal.probabilities]
    examples = [ReliabilityExample(obs.row.event_id, obs.row.modality, obs.quality,
                                   ranked(obs.signal.probabilities, 1)[0].species == obs.row.label)
                for obs in clean]
    if not augment:
        return examples
    by_event: dict[str, set[Modality]] = {}
    for obs in clean:
        by_event.setdefault(obs.row.event_id, set()).add(obs.row.modality)
    dropped = dropout_assignments([event for event, names in by_event.items() if len(names) == 2],
                                  config.seed, config.modality_dropout.audio, config.modality_dropout.image)
    rows = validate_manifest(manifest)
    reference = _blur_reference(rows, _valid_image_quality(rows, config))
    for modality, head in heads.items():
        selected = sorted((obs for obs in clean if obs.row.modality == modality
                           and dropped.get(obs.row.event_id) != modality), key=lambda obs: obs.row.id)
        if len({obs.row.event_id for obs in clean if obs.row.modality == modality}) < config.fusion.min_validation:
            continue
        rng = np.random.default_rng(config.seed)
        rng.shuffle(selected)
        for i, obs in enumerate(selected[:config.fusion.max_augmented_per_modality]):
            row = obs.row
            try:
                quality, vectors = (_augment_audio(row, head, i, config) if modality == "audio"
                                    else _augment_image(row, head, i, reference, config))
            except (ImportError, RuntimeError) as exc:
                LOG.warning("Adaptive fusion %s proceeds with available validation samples because degradation "
                            "encoding is unavailable (%s)", modality, exc)
                break
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                LOG.warning("Skipping validation degradation for %s (%s)", row.id, exc)
                continue
            embeddings = MediaEmbeddings({row.id: vectors} if len(vectors) else {}, set(), head.encoder, "augmentation")
            probabilities = head.probabilities(embeddings, [row.id]).iloc[0].dropna().to_dict()
            correct = bool(probabilities and ranked(probabilities, 1)[0].species == row.label)
            examples.append(ReliabilityExample(row.event_id, modality, quality, correct, augmented=True))
    return examples


def reliability_for(observations: Sequence[Observation], heads: dict[Modality, SpeciesHead], manifest: pd.DataFrame,
                    config: ProjectConfig) -> Reliability:
    """Fit once per matching heads, validation roster and fusion settings."""
    path = config.paths.models / "fusion_reliability.json"
    rows = manifest.loc[manifest["split"].isin(["train", "val"]), ["id", "event_id", "label", "split"]]
    sig = hashlib.sha256(repr((sorted((name, head.fit_id) for name, head in heads.items()),
                               rows.sort_values("id").to_dict("records"), config.seed, config.fusion,
                               config.modality_dropout, config.holdout_species, config.audio, config.vision,
                               [(obs.row.id, obs.quality.model_dump(), dict(obs.signal.probabilities))
                                for obs in observations if obs.row.split == "val"])).encode()).hexdigest()
    if heads and path.is_file():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("signature") == sig:
            return Reliability({key: tuple(values) for key, values in cached["coefficients"].items()})
    fitted = fit_reliability(validation_examples(observations, heads, manifest, config) if heads else [], config)
    if heads:
        save_json(path, {"signature": sig, "coefficients": fitted.coefficients,
                         "fallback_modalities": [name for name in MODALITIES if name not in fitted.coefficients]})
    return fitted
