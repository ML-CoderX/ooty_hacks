"""Offline acceptance fixture with deliberately injected data-quality issues."""

from __future__ import annotations

import shutil
import wave
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..schema import atomic_write
from .common import write_csv
from .esc50 import NOISE_CLASSES
from .pairing import SpeciesMapping


def _audio(path: Path, index: int) -> None:
    def encode(target: Path) -> None:
        generator = np.random.default_rng(index)
        samples = generator.integers(-1200, 1201, size=1600, dtype=np.int16)
        with wave.open(str(target), "wb") as media:
            media.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            media.writeframes(samples.astype("<i2", copy=False).tobytes())

    if not path.is_file():
        atomic_write(path, encode)


def _image(path: Path, index: int) -> None:
    if not path.is_file():
        rng = np.random.default_rng(index)
        pixels = rng.integers(0, 255, size=(24, 24, 3), dtype=np.uint8)
        atomic_write(path, lambda target: Image.fromarray(pixels).save(target, format="PNG"))


def prepare_fixture(data: Path, mappings: list[SpeciesMapping]) -> dict:
    """Write tiny synthetic media and native-style metadata for each adapter."""
    raw = data / "raw"
    bird = raw / "birdclef"
    images = raw / "images"
    esc = raw / "esc50"
    bird_rows = []
    image_rows = []
    for species_index, species in enumerate(mappings):
        for index in range(17):
            sample = species_index * 17 + index
            filename = f"{species.audio_label}/clip-{index:02d}.wav"
            _audio(bird / "train_audio" / filename, sample)
            bird_rows.append({
                "filename": filename, "primary_label": species.audio_label,
                "date": "" if index == 0 else "2024-07-15",
                "latitude": None if index == 0 else 11.4,
                "longitude": None if index == 0 else 76.7,
                "site_id": None if index == 0 else "fixture-audio-site",
            })
            name = f"frame-{sample:03d}.png"
            _image(images / name, sample)
            image_rows.append({
                "file_path": name, "category": species.image_label,
                "location": "" if index == 0 else "fixture-camera-site",
                "datetime": "" if index == 0 else "2024-08-11T05:30:00Z",
                "sequence_id": f"fixture-sequence-{sample:03d}",
            })
    for index in range(3):
        original = bird_rows[index]
        duplicate = f"{mappings[0].audio_label}/duplicate-{index}.wav"
        target = bird / "train_audio" / duplicate
        atomic_write(target, lambda temp: shutil.copyfile(bird / "train_audio" / original["filename"], temp))
        bird_rows.append({**original, "filename": duplicate})
    for index in range(4):
        _audio(bird / "unlabeled_soundscapes" / f"soundscape-{index}.wav", 4000 + index)
    audio_noise = []
    for index, label in enumerate(sorted(NOISE_CLASSES)):
        filename = f"control-{index:02d}.wav"
        _audio(esc / "audio" / filename, 5000 + index)
        audio_noise.append({"filename": filename, "category": label, "fold": 1 + index % 5,
                            "src_file": f"fixture-noise-{index}"})
        image = f"empty-{index:02d}.png"
        _image(images / image, 6000 + index)
        image_rows.append({"file_path": image, "category": "empty"})
    atomic_write(images / "corrupt-fixture.png", lambda target: target.write_bytes(b""))
    image_rows.append({"file_path": "corrupt-fixture.png", "category": mappings[0].image_label})
    write_csv(bird / "train_metadata.csv", pd.DataFrame(bird_rows))
    write_csv(images / "labels.csv", pd.DataFrame(image_rows))
    write_csv(esc / "meta" / "esc50.csv", pd.DataFrame(audio_noise))
    write_csv(data / "site_metadata.csv", pd.DataFrame([
        {"site_id": "fixture-audio-site", "habitat": "woodland", "altitude_m": 850},
        {"site_id": "fixture-camera-site", "habitat": "woodland", "altitude_m": 700},
    ]))
    return {
        "exact_duplicate_audio_files": 3, "zero_length_images": 1,
        "source_events_with_injected_nulls": len(mappings) * 2,
        "note": "Media, site lookups, labels and ecological coordinates in this acceptance fixture are generated.",
    }
