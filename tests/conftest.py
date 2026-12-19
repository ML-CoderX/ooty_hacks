"""Isolated deterministic fixtures for behavioral tests only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.ingest.__main__ import build_manifest
from src.io import ROOT, config, digest, key, write_json
from src.pipeline import RunPaths


@pytest.fixture
def fixture_paths(tmp_path: Path) -> RunPaths:
    """Build a small manifest and explicitly fake cache confined to pytest."""
    paths = RunPaths(tmp_path / "manifest.parquet", tmp_path / "cache", tmp_path / "outputs",
                     ROOT / "config.yaml", tmp_path)
    settings = config()
    inventory = []

    def add(record_id: str, label: str | None, split: str, vector: list[float],
            biological: float = 0.98, quality: float = 0.1) -> None:
        path = tmp_path / f"{record_id}.png"
        Image.fromarray(np.random.default_rng(len(inventory)).integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(path)
        inventory.append({"id": record_id, "event_id": record_id, "modality": "image",
                          "path": path.name, "label": label, "split": split,
                          "source_dataset": "TEST_FIXTURE_NOT_WILDLIFE", "site_id": "fixture-site"})
        array = np.asarray([vector], dtype=np.float32)
        array /= np.linalg.norm(array, axis=1, keepdims=True)
        model = settings["image_model"]
        token = key([model, digest(path), {name: settings.get(name) for name in
                                           ("image_detection_min", "detector_checkpoint")}])
        cache = paths.cache / model / f"{record_id}.npy"
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, array, allow_pickle=False)
        write_json(cache.with_suffix(".json"), {"fingerprint": token, "regions": [
            {"xyxy": [0.12, 0.14, 0.8, 0.8], "biological": biological},
        ], "quality": {"image_blur": quality, "image_occlusion": 0.1}})

    for label, center, error in (("deer", [1, 0, 0, 0], 0.07), ("bear", [0, 1, 0, 0], 0.18)):
        for index in range(3):
            add(f"{label}-train-{index}", label, "train", center)
        for index, sign in enumerate((-1, 1)):
            add(f"{label}-val-{index}", label, "val", [*center[:3], sign * error])
        add(f"{label}-test", label, "test", center)
    for index in range(5):
        add(f"novel-{index}", None, "unlabeled", [0, 0, 1, index / 100])
    add("elk-test", "elk", "test", [0, 0, 1, 0.02])
    add("background", "__noise__", "test", [0, 0, 0, 1], biological=0.02)
    (tmp_path / "corrupt.png").write_text("invalid image data")
    inventory.append({"id": "corrupt", "event_id": "corrupt", "modality": "image",
                      "path": "corrupt.png", "split": "unlabeled", "source_dataset": "TEST_FIXTURE_NOT_WILDLIFE"})
    build_manifest(inventory, paths.manifest, root=tmp_path)
    return paths
