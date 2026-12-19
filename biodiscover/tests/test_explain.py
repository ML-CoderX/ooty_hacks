"""Check explanation provenance, sentence length and investigation ranking."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from random import Random

import pytest

from src.config import Paths, ProjectConfig, get_config
from src.explain import explain_all, explain_events
from src.pipeline import _save_stage_predictions, stage_explain
from src.schema import State, save_json, validate_predictions
from src.stub import SPECIES, fixture_clusters, fixture_predictions, generate_manifest

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    """Build the same inputs used by the stub pipeline in a temporary directory."""
    root = tmp_path_factory.mktemp("explainer")
    config = get_config().model_copy(update={
        "paths": Paths(data=root / "data", cache=root / "cache", outputs=root / "outputs"),
    })
    manifest = generate_manifest(config)
    predictions = fixture_predictions(manifest, list(SPECIES), config.seed)
    linked, clusters = fixture_clusters(predictions, manifest, config.seed)
    return config, manifest, linked, clusters


def _get_path(record: dict, path: str):
    value = record
    for key in path.split("."):
        value = value[key]
    return value


def test_numbers_from_200_seeded_explanations_match_the_record(fixture) -> None:
    config, manifest, predictions, clusters = fixture
    rng = Random(config.seed)
    seen = set()
    for _ in range(200):
        original = rng.choice(predictions)
        record = original.model_dump(mode="json")
        record["confidence"] = rng.uniform(0.6, 0.99)
        record["novelty_score"] = rng.random()
        if len(original.modalities_used) == 2:
            weight = rng.random()
            record["modality_weights"] = {"audio": weight, "image": 1 - weight}
        for window in record["evidence"]["audio_segments"]:
            window["start_s"] = rng.uniform(0, 20)
            window["end_s"] = window["start_s"] + rng.uniform(0.1, 5)
            window["score"] = rng.random()
        rendered, = explain_all([record], manifest, clusters=clusters, config=config, stub=True)
        seen.add(rendered.state)
        text, data = rendered.explanation, rendered.evidence_breakdown
        assert 2 <= len(re.split(r"\.\s", text.strip("."))) <= 4
        assert data["outcome"]["confidence"] == record["confidence"]
        assert data["novelty"]["score"] == record["novelty_score"]
        assert all(data["modalities"][name]["weight"] == record["modality_weights"][name]
                   for name in record["modalities_used"])
        if data["novelty"]["gate"]:
            assert data["novelty"]["gate"] in record["explanation_inputs"]["novelty_gates"]
        if data["audio"]:
            assert data["audio"]["window_count"] == len(record["evidence"]["audio_segments"])
            for strongest in ("best_biological", "best_noise"):
                if data["audio"][strongest] is not None:
                    assert data["audio"][strongest] in record["evidence"]["audio_segments"]
        if data["image"]:
            assert data["image"]["animal_probability"] == record["explanation_inputs"]["image_animal_probability"]
        if data["cluster"]:
            group = next(item for item in clusters if item.cluster_id == record["cluster_id"])
            assert data["cluster"]["size"] == group.size
            assert data["cluster"]["sites"] == group.sites
        numbers = list(_NUMBER.finditer(text))
        assert len(numbers) == len(data["numeric_mentions"])
        for parsed, mention in zip(numbers, data["numeric_mentions"], strict=True):
            assert parsed.span() == (mention["start"], mention["end"])
            value = _get_path(data, mention["field"])
            assert float(parsed.group()) == float(f"{value:.{mention['decimal_places']}f}")
    assert seen == set(State)


def test_queue_excludes_noise_and_artifact_clusters(fixture) -> None:
    config, manifest, predictions, clusters = fixture
    explained = explain_events(predictions, manifest, config, clusters=clusters, stub=True)
    repeated = explain_events(explained, manifest, config, clusters=clusters, stub=True)
    assert repeated == explained
    assert len(explained) == 40 and all(item.explanation and item.evidence_breakdown for item in explained)
    by_id = {row.event_id: row for row in explained}
    artifact = {cluster.cluster_id for cluster in clusters if cluster.environmental_artifact}
    assert artifact
    excluded = [row for row in explained if row.state == State.NOISE or row.cluster_id in artifact]
    assert excluded and all(row.investigation_priority == 0 for row in excluded)
    with (config.paths.outputs / "investigation_queue.csv").open(newline="", encoding="utf-8") as stream:
        queued = list(csv.DictReader(stream))
    assert len(queued) == len(explained) - len(excluded) and len(queued) >= 10
    assert all(by_id[row["event_id"]].state != State.NOISE and int(row["cluster_id"]) not in artifact
               for row in queued[:50])
    assert all(float(row["priority"]) == by_id[row["event_id"]].investigation_priority and row["top_reasons"]
               for row in queued)
    assert queued == sorted(queued, key=lambda row: (-float(row["priority"]), row["event_id"]))
    for item in explained:
        priority = item.evidence_breakdown["priority"]
        assert all(0 <= value <= 1 for value in priority["components"].values())
        if item not in excluded:
            assert math.isclose(item.investigation_priority, sum(priority["weighted_terms"].values()))


def test_explain_stage_reads_non_stub_artifacts(fixture, tmp_path: Path) -> None:
    """Exercise the ordinary stage entry point with a non-stub-shaped local snapshot."""
    _, manifest, predictions, clusters = fixture
    config: ProjectConfig = get_config().model_copy(update={
        "paths": Paths(data=tmp_path / "data", cache=tmp_path / "cache", outputs=tmp_path / "outputs"),
    })
    config.paths.data.mkdir()
    manifest.assign(source_dataset="local-camera-audio").to_parquet(config.paths.manifest, index=False)
    _save_stage_predictions(config.paths.outputs / "stages/predictions.clustered.json", predictions, False)
    save_json(config.paths.outputs / "clusters.json", {
        "stub": False, "clusters": [item.model_dump(mode="json") for item in clusters],
    })
    path = stage_explain(config, False)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["stub"] is False
    original = validate_predictions(data["predictions"])
    assert all("Fixture prediction" not in item.explanation for item in original)
    assert all(item.evidence_breakdown and item.explanation for item in original)
    offline = explain_all(predictions[:1], config=config)
    assert offline[0].explanation and offline[0].evidence_breakdown["outcome"]["species"] == predictions[0].species
