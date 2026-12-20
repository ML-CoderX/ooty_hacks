"""Smoke and contract tests for each dataset adapter and the demo data build."""

from __future__ import annotations

import json
import shutil
import wave
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from PIL import Image

from src.config import Paths, ProjectConfig, get_config
from src.ingest import get_adapter
from src.ingest.build import build_dataset
from src.ingest.clean import clean_manifest
from src.ingest.common import manifest_frame, media_row
from src.ingest.esc50 import NOISE_CLASSES
from src.ingest.pairing import SpeciesMapping, build_demo_events, summarize_events
from src.schema import validate_manifest


@pytest.fixture
def config(tmp_path: Path) -> ProjectConfig:
    """Isolate generated fixtures and reports from the project checkout."""
    data = tmp_path / "data"
    data.mkdir()
    for name in ("species_map.csv", "label_synonyms.csv"):
        shutil.copyfile(get_config().paths.data / name, data / name)
    return get_config().model_copy(update={
        "paths": Paths(data=data, cache=tmp_path / "cache", outputs=tmp_path / "outputs"),
    })


def _wav(path: Path, tail: int = 1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(16000) + tail.to_bytes(2, "little") * 1000)
    return path


def test_birdclef_adapter_keeps_primary_label_location_season_and_soundscape(config: ProjectConfig) -> None:
    folder = config.paths.data / "raw" / "birdclef"
    _wav(folder / "train_audio" / "houcro1" / "call.wav")
    _wav(folder / "unlabeled_soundscapes" / "dawn.wav", tail=2)
    pd.DataFrame([
        {"filename": "houcro1/call.wav", "primary_label": "houcro1", "secondary_labels": "compea",
         "latitude": 11.4, "longitude": 76.7, "date": "2024-08-12"},
        {"filename": "compea/not-downloaded.wav", "primary_label": "compea", "date": "2024-08-12"},
    ]).to_csv(folder / "train_metadata.csv", index=False)
    rows = get_adapter("birdclef")(config).build_manifest()
    assert len(rows) == 2
    assert rows.iloc[0]["label"] == "houcro1"
    assert float(rows.iloc[0]["lat"]) == 11.4 and float(rows.iloc[0]["lon"]) == 76.7
    assert rows.iloc[0]["season"] == "monsoon"
    assert rows.iloc[1]["split"] == "unlabeled" and pd.isna(rows.iloc[1]["label"])
    clean, _ = clean_manifest(rows)
    assert len(validate_manifest(clean)) == 2


def test_birdclef_local_folder_fallback(config: ProjectConfig) -> None:
    _wav(config.paths.data / "raw" / "birdclef" / "train_audio" / "Great Tit" / "call.wav")
    rows = get_adapter("birdclef")(config).build_manifest()
    assert list(rows["label"]) == ["great tit"]
    assert list(rows["source_dataset"]) == ["birdclef-local"]


def test_esc50_adapter_allowlists_only_environmental_noise(config: ProjectConfig) -> None:
    directory = config.paths.data / "raw" / "esc50" / "meta"
    directory.mkdir(parents=True)
    pd.DataFrame([{"filename": f"{label}.wav", "category": label, "fold": 2, "src_file": 9}
                  for label in [*sorted(NOISE_CLASSES), "dog", "chirping_birds", "insects"]]).to_csv(
        directory / "esc50.csv", index=False,
    )
    rows = get_adapter("esc50")(config).build_manifest()
    assert set(rows["label"]) == {f"noise:{label}" for label in NOISE_CLASSES}
    assert rows.iloc[0]["quality_flags"] == ["esc50_fold:2", "esc50_source_clip:9"]


def test_camera_adapter_indexes_original_label_and_empty_frames(config: ProjectConfig) -> None:
    directory = config.paths.data / "raw" / "images"
    directory.mkdir(parents=True)
    for filename in ("frame.png", "blank.png", "background.png"):
        Image.new("RGB", (8, 8)).save(directory / filename)
    pd.DataFrame([
        {"filename": "frame.png", "category": "RED FOX", "location": "camera-a", "sequence_id": "12"},
        {"filename": "blank.png", "category": "empty"},
        {"filename": "background.png", "category": "background"},
    ]).to_csv(directory / "labels.csv", index=False)
    rows = validate_manifest(get_adapter("camera_trap")(config).build_manifest())
    assert [row.label for row in rows] == ["red fox", "noise:image", "noise:image"]
    assert "camera_sequence:ena24:12" in rows[0].quality_flags
    assert rows[0].site_id == "camera-a"


def test_real_build_keeps_sources_labels_and_events_separate(config: ProjectConfig) -> None:
    raw = config.paths.data / "raw"
    audio = _wav(raw / "audio_index" / "call.wav")
    pd.DataFrame([{"path": audio.name, "label": "Great Tit", "source_dataset": "wikimedia-commons"}]).to_csv(
        audio.parent / "labels.csv", index=False,
    )
    photo = raw / "images" / "elk.png"
    photo.parent.mkdir()
    Image.new("RGB", (8, 8)).save(photo)
    pd.DataFrame([{"path": photo.name, "label": "Elk", "source_dataset": "nacti", "site_id": "camera-a"}]).to_csv(
        photo.parent / "labels.csv", index=False,
    )
    path, audit = build_dataset(config.model_copy(update={"holdout_species": ["elk"]}), "real")
    table = pq.read_table(path)
    rows = validate_manifest(table.to_pandas())
    assert table.schema.metadata[b"fixture"] == b"false" and not audit["fixture"]
    assert {row.source_dataset: row.label for row in rows} == {"wikimedia-commons": "great tit", "nacti": "elk"}
    assert len({row.event_id for row in rows}) == 2 and not any(row.synthetic_pairing for row in rows)
    assert next(row for row in rows if row.label == "elk").split == "test"


def test_organizer_stub_has_an_explicit_dataset_swap_error(config: ProjectConfig) -> None:
    with pytest.raises(NotImplementedError, match="Prompt 12"):
        get_adapter("organizer")(config).build_manifest()


def test_cleaner_drops_exact_bytes_flags_near_duplicates_and_only_uses_site_lookup(tmp_path: Path) -> None:
    original = _wav(tmp_path / "first.wav", 1)
    duplicate = tmp_path / "copy.wav"
    shutil.copyfile(original, duplicate)
    near = _wav(tmp_path / "same-prefix.wav", 2)
    corrupt = tmp_path / "zero.wav"
    corrupt.touch()
    paths = [original, duplicate, near, corrupt]
    frame = manifest_frame([
        media_row(path, "test", path.name, "audio", " GREY   FOX ", site_id="known" if i == 0 else "other")
        for i, path in enumerate(paths)
    ]).rename(columns={"path": "filepath", "label": "primary_label", "lat": "latitude"})
    frame.loc[0, "latitude"] = 120
    clean, report = clean_manifest(
        frame, synonyms={"grey fox": "gray fox"},
        site_lookup={"known": {"habitat": "forest", "altitude_m": 321}},
    )
    first, repeated, invalid = validate_manifest(clean)
    assert report["rows_in"] == 4 and report["rows_out"] == 3 and report["duplicates_removed"] == 1
    assert report["near_duplicate_audio_rows"] == 2 and report["corrupt_files"] == 1
    assert report["missing_value_counts"]["lat"] == 3
    assert first.habitat == "forest" and first.altitude_m == 321 and first.lat is None
    assert first.label == repeated.label == "gray fox"
    assert "invalid:lat" in first.quality_flags and "imputed:altitude_m:site_id" in first.quality_flags
    assert "near_duplicate_secondary" in repeated.quality_flags
    assert repeated.habitat is None and repeated.altitude_m is None
    assert {"zero_length", "corrupt_media"} <= set(invalid.quality_flags)


def test_pairing_preserves_event_splits_noise_and_heldout_species(tmp_path: Path) -> None:
    specs = [SpeciesMapping("demo-a", "a", "bird", "bird", "woodland"),
             SpeciesMapping("demo-b", "b", "fox", "mixed", "scrub")]
    rows = []
    for mapping in specs:
        for i in range(17):
            for modality, label in (("audio", mapping.audio_label), ("image", mapping.image_label)):
                key = f"{mapping.demo_species}-{modality}-{i}"
                rows.append(media_row(tmp_path / key, "src", key, modality, label))
    rows.extend([
        media_row(tmp_path / "rain", "esc50", "rain", "audio", "noise:rain"),
        media_row(tmp_path / "empty", "ena24", "empty", "image", "noise:image"),
        media_row(tmp_path / "unlabeled", "birdclef", "unlabeled", "audio", None, "unlabeled"),
    ])
    output, holdout = build_demo_events(manifest_frame(rows), specs, 42, ["demo-b"])
    validated = validate_manifest(output)
    assert len(validated) == len(rows)
    summary = summarize_events(output)
    assert summary["modality_coverage"]["demo_species"] == {"paired": 28, "audio_only": 6, "image_only": 6}
    assert summary["per_species"]["demo-a"] == {"train": 12, "val": 4, "test": 4}
    assert summary["per_species"]["demo-b"] == {"train": 0, "val": 0, "test": 20}
    assert holdout["species"] == ["demo-b"] and len(holdout["test_events"]) == 20
    demo_rows = [row for row in validated if row.label in {"demo-a", "demo-b"}]
    assert all(row.synthetic_pairing and row.site_id.startswith("demo-") and row.lat is None for row in demo_rows)
    background = [row for row in validated if row.label in {"noise:rain", "noise:image"}]
    assert len({row.event_id for row in background}) == 1 and background[0].synthetic_pairing
    assert any(row.split == "unlabeled" and row.label is None for row in validated)


def test_build_demo_persists_audit_parquet_and_configured_holdout(config: ProjectConfig) -> None:
    config = config.model_copy(update={"holdout_species": ["demo-crow"]})
    path, audit = build_dataset(config, "demo")
    records = validate_manifest(pd.read_parquet(path))
    assert pq.read_schema(path).metadata[b"fixture"] == b"true"
    assert all(row.source_dataset.startswith("fixture:") for row in records)
    assert audit["duplicates_removed"] == 3 and audit["missing_values_total"] > 0
    assert audit["corrupt_files"] == 1 and audit["fixture_injections"]["exact_duplicate_audio_files"] == 3
    assert Counter(row.split for row in records if row.label == "demo-crow").keys() == {"test"}
    report = json.loads((config.paths.outputs / "data_audit.json").read_text(encoding="utf-8"))
    holdout = json.loads((config.paths.outputs / "holdout.json").read_text(encoding="utf-8"))
    assert report["manifest_rows"] == len(records)
    assert holdout["species"] == ["demo-crow"]


def test_pairing_balances_uneven_pools_and_keeps_surplus(tmp_path: Path) -> None:
    rows = []
    for modality, label, size in (("audio", "a", 17), ("image", "bird", 23)):
        for index in range(size):
            key = f"{modality}-{index}"
            rows.append(media_row(tmp_path / key, "src", key, modality, label))
    result, report = build_demo_events(
        manifest_frame(rows), [SpeciesMapping("demo", "a", "bird", "bird", "woodland")], 42,
    )
    assert summarize_events(result)["modality_coverage"]["demo_species"] == {
        "paired": 14, "audio_only": 3, "image_only": 3,
    }
    assert report["pairing_surplus_rows"] == 6 and len(result) == 40
    assert result[result["split"] == "unlabeled"]["label"].isna().all()
