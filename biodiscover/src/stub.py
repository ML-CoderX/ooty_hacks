"""Deterministic, explicitly synthetic media and stage outputs for teammates."""

from __future__ import annotations

import math
import wave
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from random import Random
from statistics import mean
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .config import ROOT, ProjectConfig
from .schema import (
    NOISE_LABEL, ClusterRecord, ConflictDetails, ExplanationInputs, ImageFrameEvidence, ManifestRow, NoveltyEvidence, Prediction, State,
    atomic_write, save_json, validate_manifest,
)

SPECIES = (
    "blackbird", "great tit", "common raven", "tawny owl", "common kingfisher",
    "red deer", "roe deer", "red fox", "European badger", "wild boar",
)
SITES = (("ridge", "montane woodland"), ("meadow", "grassland"), ("stream", "riparian forest"))
SINGLE_EVENTS = {3, 12, 29, 38}
METRIC_KEYS = ("accuracy", "macro_f1", "novelty_auroc", "noise_f1", "cluster_purity", "calibration_ece")


def _audio(path: Path, sample_rate: int, index: int, state: State) -> None:
    rng = np.random.default_rng(index)
    time = np.arange(sample_rate, dtype=np.float64) / sample_rate
    carrier = np.sin(2 * np.pi * (340 + index * 37) * time)
    if state is State.NOISE:
        samples = rng.normal(0, 400, size=sample_rate)
    else:
        samples = carrier * np.sin(np.pi * time) ** 2 * 4300
    with wave.open(str(path), "wb") as handle:
        handle.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        handle.writeframes(samples.astype("<i2").tobytes())


def _image(path: Path, size: int, index: int, state: State) -> None:
    image = Image.new("RGB", (size, size), (29, 56 + 5 * (index % 8), 50))
    draw = ImageDraw.Draw(image)
    if state is not State.NOISE:
        draw.ellipse((size // 4, size // 3, size * 3 // 4, size * 4 // 5), fill=(173, 141, 86))
    draw.text((8, 8), f"SYNTHETIC {index:02d}", fill=(235, 240, 224))
    image.save(path)


def generate_manifest(config: ProjectConfig, holdout_species: int = 0) -> pd.DataFrame:
    """Generate 40 observations with readable synthetic WAV and PNG media."""
    if not 0 <= holdout_species < len(SPECIES):
        raise ValueError(f"Stub holdout must be between 0 and {len(SPECIES) - 1}")
    rng = Random(config.seed)
    novel_indices = set(rng.sample(range(30, 40), 6))
    holdouts = set(rng.sample(list(SPECIES), holdout_species))
    rows: list[ManifestRow] = []
    media_dir = config.paths.data / "stub_media"
    media_dir.mkdir(parents=True, exist_ok=True)
    for index in range(40):
        taxon = SPECIES[index % len(SPECIES)]
        site, habitat = SITES[index % len(SITES)]
        modalities = ("audio", "image")
        if index in SINGLE_EVENTS:
            modalities = ("audio",) if index in {3, 29} else ("image",)
        if index >= 30:
            state = State.NOVEL if index in novel_indices else State.NOISE
        elif taxon in holdouts:
            state = State.NOVEL
        else:
            state = State.AMBIGUOUS if index in {27, 28, 29} else State.KNOWN
        split = "unlabeled" if state is State.NOVEL else (
            "train" if index < 20 else "val" if index < 24 else "test"
        )
        for modality in modalities:
            record = f"stub-{index:02d}-{modality}"
            path = media_dir / (record + (".wav" if modality == "audio" else ".png"))
            if modality == "audio":
                atomic_write(path, lambda out: _audio(out, config.audio.input_sample_rate_hz, index + config.seed, state))
            else:
                atomic_write(path, lambda out: _image(out, config.vision.image_size_px, index, state))
            label = taxon if state is State.KNOWN else NOISE_LABEL if state is State.NOISE else None
            if state is State.AMBIGUOUS:
                label = taxon if modality == "audio" else SPECIES[(index + 1) % len(SPECIES)]
            rows.append(ManifestRow(
                id=record, event_id=f"stub-{index:02d}", modality=modality,
                path=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
                label=label, split=split, site_id=site, habitat=habitat, season="monsoon",
                timestamp=datetime(2026, 8, 1, tzinfo=timezone.utc) + timedelta(hours=index),
                lat=11.39 + (index % 3) * 0.015, lon=76.68 + (index % 3) * 0.015,
                altitude_m=1820 + (index % 3) * 110, source_dataset="stub_synthetic",
                synthetic_pairing=len(modalities) > 1, quality_flags=["synthetic_media", f"fixture_{state.value}"],
            ))
    return pd.DataFrame([row.model_dump() for row in rows])


def embed_manifest(manifest: pd.DataFrame, config: ProjectConfig) -> Path:
    """Write fake vectors to the reserved stub cache namespace."""
    target = config.paths.embeddings / f"stub-{config.seed}"
    target.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(sorted(validate_manifest(manifest), key=lambda item: item.id)):
        path = target / f"{row.id}.npy"
        if not path.exists():
            rng = np.random.default_rng([config.seed, index])
            vector = rng.normal(size=16).astype(np.float32)
            atomic_write(path, lambda temporary: np.save(temporary, vector, allow_pickle=False))
    manifest_path = target / "index.json"
    save_json(manifest_path, {"stub": True, "seed": config.seed, "records": len(manifest)})
    return manifest_path


def train_fixture(manifest: pd.DataFrame, config: ProjectConfig) -> Path:
    """Write the stub label roster without training a classifier."""
    labels = sorted({row.label for row in validate_manifest(manifest)
                     if row.split == "train" and row.label not in (None, NOISE_LABEL)})
    path = config.paths.heads / "stub.json"
    save_json(path, {"stub": True, "species": labels, "seed": config.seed})
    return path


def fixture_predictions(manifest: pd.DataFrame, labels: list[str], seed: int) -> list[Prediction]:
    """Produce deterministic exercise data covering every outcome state."""
    rng = Random(seed)
    by_event: dict[str, list[ManifestRow]] = defaultdict(list)
    for row in validate_manifest(manifest):
        by_event[row.event_id].append(row)
    records = []
    for event, group in sorted(by_event.items()):
        state = State(next(flag.removeprefix("fixture_") for flag in group[0].quality_flags
                           if flag.startswith("fixture_")))
        modalities = [row.modality for row in group]
        score = round(rng.uniform(0.66, 0.96), 3)
        novelty = round(rng.uniform(0.77, 0.98) if state is State.NOVEL else rng.uniform(0.02, 0.40), 3)
        audio_weight = round(rng.uniform(0.34, 0.66), 3) if len(modalities) == 2 else float("audio" in modalities)
        species = group[0].label if state is State.KNOWN else None
        candidates = ([species] if species else []) + [label for label in labels if label != species]
        evidence: dict[str, list[dict[str, Any]]] = {"audio_segments": [], "image_boxes": []}
        gates = []
        for row in group:
            label = row.label or "unidentified"
            if row.modality == "audio":
                kind = ("noise" if state is State.NOISE else "overlap" if state is State.AMBIGUOUS else "biological")
                evidence["audio_segments"].append({"start_s": 0.12, "end_s": 0.81,
                                                    "label": "rain" if kind == "noise" else label,
                                                    "kind": kind, "score": score})
            elif state is not State.NOISE:
                for x in (0.0, 0.5):
                    evidence["image_boxes"].append({"record_id": row.id, "xyxy": (x, 0.5, x + 0.5, 1),
                                                    "x": x, "y": 0.5, "w": 0.5, "h": 0.5,
                                                    "label": label, "score": score})
            if state is not State.NOISE:
                reason = {State.KNOWN: "ok", State.NOVEL: "high_novelty", State.AMBIGUOUS: "borderline"}[state]
                gates.append(NoveltyEvidence(
                    record_id=row.id, modality=row.modality, candidate_class=row.label or candidates[0], score=novelty,
                    threshold=round(novelty + 0.02, 3) if state is State.AMBIGUOUS else 0.63,
                    reason_code=reason, knn_distance=round(novelty * 0.84, 3),
                ))
        conflict = None
        if state is State.AMBIGUOUS and len(modalities) == 2:
            labels_by_media = {row.modality: row.label for row in group}
            conflict = ConflictDetails(
                audio={"species": labels_by_media["audio"], "prob": max(score, 0.82)},
                image={"species": labels_by_media["image"], "prob": round(max(score, 0.82) - 0.03, 3)},
                posterior_margin=0.04, resolution="ambiguous",
            )
        quality = {"audio_snr_db": round(rng.uniform(5, 22), 2) if "audio" in modalities else None,
                   "image_blur": round(rng.uniform(0.08, 0.35), 3) if "image" in modalities else None,
                   "image_occlusion": 0.12 if "image" in modalities else None}
        animal_probability = (round(1 - score, 3) if state is State.NOISE else score) if "image" in modalities else None
        records.append(Prediction(
            event_id=event, state=state, species=species, confidence=score,
            top_k=[{"species": name, "prob": round(score / (rank + 1), 3)}
                   for rank, name in enumerate(candidates[:3])] if state in {State.KNOWN, State.AMBIGUOUS} else [],
            novelty_score=novelty, cluster_id=-1, modalities_used=modalities,
            modality_weights={"audio": audio_weight, "image": round(1 - audio_weight, 3)},
            quality=quality,
            eco_plausibility=0.78 if species else 0.5, conflict=conflict is not None, conflict_details=conflict,
            explanation="Synthetic fixture awaiting the explanation stage.",
            investigation_priority=novelty, evidence=evidence,
            explanation_inputs=ExplanationInputs(
                novelty_gates=gates,
                image_animal_probability=animal_probability,
                image_frames=[ImageFrameEvidence(record_id=row.id, animal_probability=animal_probability,
                              blur=quality["image_blur"], occlusion=quality["image_occlusion"], empty=state is State.NOISE)
                              for row in group if row.modality == "image"],
                ecology_components={"habitat": 0.88, "altitude": 0.68} if species else {},
            ),
        ))
    return records


def fixture_clusters(
    predictions: list[Prediction], manifest: pd.DataFrame, seed: int,
) -> tuple[list[Prediction], list[ClusterRecord]]:
    """Assign seed-random cluster IDs and construct consistent cluster records."""
    rng = Random(seed)
    candidates = [item for item in predictions if item.state is State.NOVEL]
    if not candidates:
        return predictions, []
    count = min(3, len(candidates))
    ids = rng.sample(range(100, 999), count)
    rng.shuffle(candidates)
    groups = {cluster_id: candidates[index::count] for index, cluster_id in enumerate(ids)}
    assignments = {item.event_id: cluster_id for cluster_id, group in groups.items() for item in group}
    contexts = defaultdict(list)
    for row in validate_manifest(manifest):
        contexts[row.event_id].append(row)
    clusters = []
    for cluster_id, group in sorted(groups.items()):
        members = sorted(item.event_id for item in group)
        metadata = [row for event in members for row in contexts[event]]
        angle = 2 * math.pi * rng.random()
        clusters.append(ClusterRecord(
            cluster_id=cluster_id, size=len(members), member_event_ids=members,
            centroid_2d=(round(math.cos(angle), 4), round(math.sin(angle), 4)),
            mean_novelty=round(mean(item.novelty_score for item in group), 4),
            sites=sorted({row.site_id for row in metadata if row.site_id}),
            habitats=sorted({row.habitat for row in metadata if row.habitat}),
            representative_ids=members[:2], status="unnamed", name=None,
            environmental_artifact=cluster_id == min(groups),
            artifact_reasons=["synthetic_repeating_background"] if cluster_id == min(groups) else [],
        ))
    return [item.model_copy(update={"cluster_id": assignments.get(item.event_id, -1)})
            for item in predictions], clusters


def fixture_metrics(predictions: list[Prediction]) -> dict[str, Any]:
    """Return placeholder performance fields and counts of simulated outputs."""
    counts = Counter(item.state.value for item in predictions)
    return {"stub": True, "n_events": len(predictions), "state_counts": dict(sorted(counts.items())),
            **dict.fromkeys(METRIC_KEYS)}


def fixture_coordinates(predictions: list[Prediction], groups: list[ClusterRecord], seed: int) -> pd.DataFrame:
    """Create a deterministic display layout for the synthetic dashboard events."""
    rng = np.random.default_rng(seed)
    labels = sorted({row.species for row in predictions if row.species})
    centres = {label: 2.8 * np.array([math.cos(angle), math.sin(angle)])
               for label, angle in zip(labels, np.linspace(0, 2 * math.pi, len(labels), endpoint=False))}
    grouped = {group.cluster_id: np.array(group.centroid_2d) * 1.25 for group in groups}
    records = []
    for row in predictions:
        center = grouped.get(row.cluster_id, centres.get(row.species, np.array([0, -4 if row.state == State.NOISE else 4])))
        x, y = center + rng.normal(0, 0.15, 2)
        records.append({"event_id": row.event_id, "x": x, "y": y, "has_audio": "audio" in row.modalities_used,
                        "has_image": "image" in row.modalities_used, "state": row.state.value,
                        "cluster_id": row.cluster_id})
    return pd.DataFrame(records)
