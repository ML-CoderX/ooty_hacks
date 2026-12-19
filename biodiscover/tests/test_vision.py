"""Verify image cache reuse, image evidence, degradation and corrupt-frame handling."""

from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import pytest

from src import vision
from src.config import Paths, ProjectConfig, get_config
from src.evaluate import image_empty_metrics
from src.ingest.common import manifest_frame, media_row
from src.schema import ImageBox
from src.vision_signal import load_image, pixel_quality


@pytest.fixture
def config(tmp_path: Path) -> ProjectConfig:
    """Allocate a manifest and cache under an isolated directory."""
    paths = Paths(data=tmp_path / "data", cache=tmp_path / "cache", outputs=tmp_path / "outputs")
    paths.data.mkdir()
    return get_config().model_copy(update={"paths": paths})


def test_embed_images_hits_cache_and_flags_truncated_files(config, monkeypatch, caplog) -> None:
    entries = []
    for i, (name, level, split) in enumerate([
        ("empty", 32, "train"), ("fox", 210, "train"), ("empty", 36, "test"), ("fox", 190, "test"),
    ]):
        filename = config.paths.data / f"gray-{i}.png"
        Image.new("L", (65, 61), level).save(filename)
        entries.append(media_row(filename, "ena24", str(i), "image", name, split))
    bad = config.paths.data / "truncated.png"
    good = config.paths.data / "gray-0.png"
    bad.write_bytes(good.read_bytes()[:50])
    entries.append(media_row(bad, "ena24", "bad", "image", "fox", "test"))
    manifest_frame(entries).to_parquet(config.paths.manifest, index=False)
    assert load_image(good).getpixel((0, 0)) == (32, 32, 32)

    calls = []

    def fake_images(images, _):
        calls.extend(images)
        vectors = np.zeros((len(images), 512), dtype=np.float32)
        for i, image in enumerate(images):
            vectors[i, int(np.asarray(image).mean() > 127)] = 1
        return vectors

    monkeypatch.setattr(vision, "encode_images", fake_images)
    monkeypatch.setattr(vision, "_text_vectors", lambda prompts, _: np.eye(512, dtype=np.float32)[[0, 0, 1, 1]])
    with caplog.at_level("INFO"):
        ids, first = vision.embed_images(config=config)
        ids_again, second = vision.embed_images(config=config)
    assert len(calls) == 24 and ids_again == ids and len(ids) == 4
    assert first.shape == (4, 1024) and np.array_equal(first, second)
    assert np.array_equal(first[:, :512], first[:, 512:])
    assert np.array_equal(vision.load_image_vector(ids[0], config), first[0, :512])
    assert "Image embedding cache hits 4/4 (100.0%)" in caplog.text

    quality = {row["id"]: row for row in pq.read_table(config.paths.cache / "quality/image.parquet").to_pylist()}
    assert "corrupt_media" in quality[entries[-1]["id"]]["quality_flags"]
    assert "image_noise" in quality[entries[2]["id"]]["quality_flags"]
    assert quality[entries[3]["id"]]["p_animal"] > 0.65
    report = image_empty_metrics(vision.manifest_images(config), quality, config)
    assert report["status"] == "measured" and report["scoring"] == ["hybrid"]
    assert report["confusion_matrix"] == [[1, 0], [0, 1]]

    Image.new("L", (65, 61), 80).save(good)
    assert vision.load_image_vector(ids[0], config) is None
    vision.embed_images(config=config)
    assert len(calls) == 30


def test_tile_evidence_and_pixel_degradation(config) -> None:
    species = dict(zip(("fox", "deer"), np.eye(2)))
    maximum, boxes = vision.tile_evidence("a", np.eye(2)[[0, 0, 1, 1]], species, config)
    assert maximum == {"deer": 1.0, "fox": 1.0}
    assert {box.label for box in boxes} == {"fox", "deer"}
    assert (boxes[-1].x, boxes[-1].y, boxes[-1].w, boxes[-1].h) == (0.5, 0.5, 0.5, 0.5)
    assert ImageBox.model_validate(boxes[-1].model_dump()) == boxes[-1]

    rng = np.random.default_rng(42)
    clean = Image.fromarray(rng.integers(0, 255, size=(224, 224), dtype=np.uint8))
    blur = [pixel_quality(vision.degrade_image(clean, "blur", level), config.vision)["laplacian_variance"]
            for level in (1, 2, 3)]
    assert blur[0] > blur[1] > blur[2]
    masks = [np.asarray(vision.degrade_image(clean, "occlusion", level, seed=12))[:, :, 0] == 127
             for level in (1, 2, 3)]
    assert [mask.mean() for mask in masks] == pytest.approx([0.10, 0.25, 0.40], abs=0.01)
    assert (masks[0] <= masks[1]).all() and (masks[1] <= masks[2]).all()
    assert np.asarray(vision.degrade_image(clean, "brightness", 3)).mean() < np.asarray(clean).mean()
