"""Smoke tests for the shared artifacts and validation failures."""

from __future__ import annotations

import csv
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from src.config import Paths, ProjectConfig, get_config
from src.pipeline import STAGES, run_pipeline
from src.schema import ClusterRecord, State, validate_manifest, validate_predictions


def isolated_config(root: Path) -> ProjectConfig:
    """Give each test a fresh filesystem without changing the checked-in config."""
    return get_config().model_copy(update={
        "paths": Paths(data=root / "data", cache=root / "cache", outputs=root / "outputs"),
    })


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> ProjectConfig:
    """Run the full fixture against an isolated artifact directory."""
    config = isolated_config(tmp_path_factory.mktemp("biodiscover"))
    run_pipeline(config, stub=True)
    return config


def load_json(path: Path) -> dict:
    """Read one generated test artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def test_predictions_json_passes_schema_validation(generated: ProjectConfig) -> None:
    payload = load_json(generated.paths.outputs / "predictions.json")
    assert payload["stub"] is True
    predictions = validate_predictions(payload["predictions"])
    assert len(predictions) == 40
    assert Counter(item.state for item in predictions) == {
        State.KNOWN: 27, State.NOVEL: 6, State.NOISE: 4, State.AMBIGUOUS: 3,
    }
    assert sum(len(item.modalities_used) == 1 for item in predictions) == 4
    assert len({item.species for item in predictions if item.species}) == 10


def test_broken_prediction_is_rejected(generated: ProjectConfig) -> None:
    payload = load_json(generated.paths.outputs / "predictions.json")
    broken = deepcopy(payload["predictions"][0])
    broken["confidence"] = 1.5
    with pytest.raises(ValidationError, match="confidence"):
        validate_predictions([broken])
    del broken["event_id"]
    with pytest.raises(ValidationError, match="event_id"):
        validate_predictions([broken])


def test_artifacts_agree_on_events_and_clusters(generated: ProjectConfig) -> None:
    paths = generated.paths
    manifest = validate_manifest(pd.read_parquet(paths.manifest))
    assert pq.read_schema(paths.manifest).metadata[b"stub"] == b"true"
    assert len(manifest) == 76 and len({row.site_id for row in manifest}) == 3
    assert all(Path(row.path).is_file() for row in manifest)
    predictions = validate_predictions(load_json(paths.outputs / "predictions.json")["predictions"])
    cluster_data = load_json(paths.outputs / "clusters.json")
    clusters = [ClusterRecord.model_validate(model) for model in cluster_data["clusters"]]
    assert cluster_data["stub"] is True
    assert {event for group in clusters for event in group.member_event_ids} == {
        item.event_id for item in predictions if item.state is State.NOVEL
    }
    assert {item.cluster_id for item in predictions if item.cluster_id != -1} == {
        group.cluster_id for group in clusters
    }
    with (paths.outputs / "predictions.csv").open(newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert [row["event_id"] for row in csv_rows] == [item.event_id for item in predictions]
    assert all(row["stub"] == "true" for row in csv_rows)
    metrics = load_json(paths.outputs / "metrics.json")
    assert metrics["system"]["status"] == "stub"
    assert metrics["known_species_recognition"]["fused"]["macro_f1"]["value"] is None


def test_stage_entry_points_and_skip_embed(generated: ProjectConfig, tmp_path: Path) -> None:
    independent = isolated_config(tmp_path / "independent")
    for stage in STAGES:
        run_pipeline(independent, stub=True, stage=stage)
    original = generated.paths.outputs / "predictions.json"
    assert (independent.paths.outputs / original.name).read_bytes() == original.read_bytes()
    skipped = isolated_config(tmp_path / "skipped")
    run_pipeline(skipped, stub=True, skip_embed=True)
    assert not list(skipped.paths.embeddings.rglob("*.npy"))
    assert (skipped.paths.outputs / original.name).read_bytes() == original.read_bytes()


def test_holdout_leaves_species_out_of_train_and_validation(tmp_path: Path) -> None:
    config = isolated_config(tmp_path)
    run_pipeline(config, stub=True, skip_embed=True, holdout_species=2)
    names = load_json(config.paths.heads / "stub.json")["species"]
    rows = validate_manifest(pd.read_parquet(config.paths.manifest))
    assert len(names) == 8
    assert all(row.label is None or row.label in names for row in rows if row.split in {"train", "val"})
