"""Construct an explicitly simulated modality-head benchmark for fixture manifests."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .audio_signal import audio_quality, load_audio
from .config import ROOT, ProjectConfig
from .fusion import ModalitySignal, Reliability, ReliabilityExample, fit_reliability
from .fusion_inputs import Observation, dropout_assignments
from .noise import white_noise
from .schema import Quality, State, validate_manifest
from .vision import degrade_image, image_truth, load_image, pixel_quality


def _generator(seed: int, key: str) -> np.random.Generator:
    number = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    return np.random.default_rng([seed, number])


def _score(label: str, classes: list[str], quality: float, draw: float, opponent: str) -> dict[str, float]:
    correct = draw < 0.10 + 0.88 * quality
    winner = label if correct and label in classes else opponent
    confidence = 0.76 + 0.22 * quality
    remaining = (1 - confidence) / (len(classes) - 1)
    return {name: confidence if name == winner else remaining for name in classes}


def fixture_observations(manifest: pd.DataFrame, config: ProjectConfig) -> tuple[list[Observation], Reliability]:
    """Simulate quality-dependent head errors on the demo val and test splits."""
    rows = validate_manifest(manifest)
    if any(not row.source_dataset.startswith(("fixture:", "stub_")) for row in rows):
        raise ValueError("Fixture scores require an entirely synthetic manifest")
    classes = sorted({row.label for row in rows if row.split == "train" and image_truth(row.label) == 1
                      and row.label not in config.holdout_species})
    if len(classes) < 2:
        raise ValueError("Fixture fusion requires two or more training species")
    usable = [row for row in rows if not {"corrupt_media", "missing_file"}.intersection(row.quality_flags)]
    paired: dict[str, set[str]] = {}
    for row in usable:
        if row.split == "val":
            paired.setdefault(row.event_id, set()).add(row.modality)
    drops = dropout_assignments([key for key, names in paired.items() if len(names) == 2], config.seed,
                                config.modality_dropout.audio, config.modality_dropout.image)
    observations, examples = [], []
    processed = {"audio": 0, "image": 0}
    for row in sorted(usable, key=lambda item: item.id):
        if row.label is None:
            continue
        rng = _generator(config.seed, row.id)
        audio_quality_index = _generator(config.seed, row.event_id).uniform(0.06, 0.94)
        latent = float(np.clip((audio_quality_index if row.modality == "audio" else 1 - audio_quality_index)
                              + rng.normal(0, 0.17), 0.03, 0.97))
        quality = (Quality(audio_snr_db=35 * latent - 6, audio_biological_fraction=latent,
                           image_blur=None, image_occlusion=None) if row.modality == "audio"
                   else Quality(audio_snr_db=None, image_blur=latent, image_occlusion=1 - latent,
                                image_brightness=latent / 2))
        label = row.label
        if image_truth(label) == 0:
            observations.append(Observation(row, ModalitySignal({}, state=State.NOISE), quality))
            continue
        opponent = str(rng.choice([name for name in classes if name != label]))
        draw = float(rng.random())
        known = label in classes
        probabilities = _score(label, classes, latent, draw, opponent)
        novelty = min(1.0, float(0.2 * rng.random()) + (0 if known else 0.8))
        observations.append(Observation(row, ModalitySignal(probabilities, novelty,
                                                            State.KNOWN if known else State.NOVEL), quality))
        if row.split != "val" or not known:
            continue
        examples.append(ReliabilityExample(row.event_id, row.modality, quality, max(probabilities, key=probabilities.get) == label))
        if drops.get(row.event_id) == row.modality or processed[row.modality] >= config.fusion.max_augmented_per_modality:
            continue
        index = processed[row.modality]
        processed[row.modality] += 1
        level = 1 + index % 3
        if row.modality == "audio":
            wave, _ = load_audio(ROOT / row.path)
            degraded = white_noise(wave, (20, 10, 5)[level - 1], rng)
            snr = audio_quality(degraded, config.audio)["snr_db"]
            visible = latent * (1 - 0.20 * level)
            degraded_quality = Quality(audio_snr_db=min(snr, quality.audio_snr_db), audio_biological_fraction=visible,
                                       image_blur=None, image_occlusion=None)
        else:
            kind = ("blur", "occlusion", "brightness")[(index // 3) % 3]
            image = degrade_image(load_image(ROOT / row.path), kind, level, seed=config.seed + index)
            stats = pixel_quality(image, config.vision)
            visible = latent * (1 - 0.20 * level)
            degraded_quality = Quality(audio_snr_db=None, image_blur=visible,
                                       image_occlusion=max(1 - visible, stats["central_low_texture"]),
                                       image_brightness=stats["brightness"])
        augmented_probs = _score(label, classes, visible, draw, opponent)
        examples.append(ReliabilityExample(row.event_id, row.modality, degraded_quality,
                                           max(augmented_probs, key=augmented_probs.get) == label, augmented=True))
    return observations, fit_reliability(examples, config)
