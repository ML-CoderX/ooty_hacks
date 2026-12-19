"""Behavioral smoke tests for all pipeline stages."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src import adaption_stage
from src.acceptance import check
from src.ecology import fit_profiles, plausibility
from src.evaluate import evaluate
from src.features import Cache, Features, quality_weight
from src.inference import adaptive_fusion, predict_event
from src.ingest.__main__ import build_manifest, normalize_label
from src.io import ROOT, config, read_json
from src.pipeline import RunPaths, run
from src.promotion import promote
from src.recognition import SpeciesHead, learn_threshold
from src.schema import read_manifest


def test_validation_and_duplicate_splits(tmp_path: Path) -> None:
    first = {"id": "a", "event_id": "a", "modality": "audio", "path": "input.wav",
             "split": "train", "label": "  Common   DEER ", "source_dataset": "test", "lat": "999"}
    (tmp_path / "input.wav").write_bytes(b"same")
    second = first | {"id": "b", "event_id": "b", "split": "test"}
    with pytest.raises(ValueError, match="crosses splits"):
        build_manifest([first, second], tmp_path / "manifest.parquet", tmp_path)
    build_manifest([first], tmp_path / "manifest.parquet", tmp_path, {"common deer": "cervus elaphus"})
    row = read_manifest(tmp_path / "manifest.parquet")[0]
    assert row["lat"] is None and "invalid_lat" in row["quality_flags"]
    assert row["label"] == "cervus elaphus"
    assert normalize_label("  NA ", {}) is None


def test_adaptive_gate_and_fusion() -> None:
    settings = config()
    assert learn_threshold([0.1], settings) is None
    assert learn_threshold([0.1, 0.2], settings) != learn_threshold([0.2, 0.4], settings)
    clear = quality_weight("image", {"image_blur": 0.1, "image_occlusion": 0.1})
    degraded = quality_weight("image", {"image_blur": 0.8, "image_occlusion": 0.7})
    audio = quality_weight("audio", {"audio_snr_db": 10})
    assert quality_weight("audio", {"audio_snr_db": 1}) < audio
    scores = {"audio": {"owl": 0.9}, "image": {"owl": 0.3}}
    weights, result = adaptive_fusion({"audio": audio, "image": clear}, scores)
    weak, alternative = adaptive_fusion({"audio": audio, "image": degraded}, scores)
    assert abs(sum(weights.values()) - 1) < 1e-10 and weak["image"] < weights["image"]
    assert alternative["owl"] > result["owl"]
    assert adaptive_fusion({"audio": audio}, scores)[0] == {"audio": 1.0, "image": 0.0}


def test_cache_tracks_corrupt_media_and_no_recomputation(fixture_paths: RunPaths) -> None:
    cache = Cache(fixture_paths.cache, config(), offline=True, root=fixture_paths.root)
    rows = {row["id"]: row for row in read_manifest(fixture_paths.manifest)}
    assert cache.get(rows["deer-test"]) is not None
    assert cache.get(rows["corrupt"]) is None
    assert cache.hits == 1 and cache.computed == 0
    assert cache.errors["corrupt"].startswith("corrupt_media")


def test_ecology_neutral_for_missing_metadata(fixture_paths: RunPaths) -> None:
    rows = read_manifest(fixture_paths.manifest)
    history = fit_profiles(rows)
    test = next(row for row in rows if row["id"] == "deer-test")
    assert plausibility("deer", [test], history)[0] > 0.5
    assert plausibility("deer", [test | {"site_id": None}], history)[0] == 0.5


def test_mixed_event_retains_overlapping_calls_and_multiple_boxes(
    fixture_paths: RunPaths, monkeypatch: pytest.MonkeyPatch,
) -> None:
    head_a = SpeciesHead(None, np.array([1.0, 0]), 0.05, 2)
    head_b = SpeciesHead(None, np.array([0, 1.0]), 0.05, 2)
    heads = {"audio": {"bird a": head_a, "bird b": head_b}, "image": {"deer": head_a}}
    row = read_manifest(fixture_paths.manifest)[0]
    audio = Features(np.eye(2), [{"start_s": 0, "end_s": 5, "biological": 0.9},
                                {"start_s": 2.5, "end_s": 7.5, "biological": 0.9}], {"audio_snr_db": 14})
    image = Features(np.array([[1, 0], [1, 0.0]]), [{"xyxy": [0, 0, 0.2, 0.3], "biological": 0.9},
                                                       {"xyxy": [0.4, 0.4, 0.7, 0.8], "biological": 0.8}],
                     {"image_blur": 0.1, "image_occlusion": 0.1})
    cache = Cache(fixture_paths.cache, config(), offline=True)
    monkeypatch.setattr(cache, "get", lambda row: audio if row["modality"] == "audio" else image)
    result, _ = predict_event([row | {"modality": "audio"}, row], cache, heads, {}, config())
    assert result["state"] == "ambiguous" and result["species"] is None and not result["conflict"]
    assert len(result["evidence"]["audio_segments"]) == len(result["evidence"]["image_boxes"]) == 2
    assert result["evidence"]["audio_segments"][0]["end_s"] > result["evidence"]["audio_segments"][1]["start_s"]


def test_review_cache_modes_with_mocked_sdk(
    fixture_paths: RunPaths, monkeypatch: pytest.MonkeyPatch,
) -> None:
    predictions, _ = run(fixture_paths, offline=True)
    monkeypatch.setenv("ADAPTION_API_KEY", "mocked-test-key")
    monkeypatch.setattr(adaption_stage, "_request", lambda model, payload, timeout: (
        {"action": payload["allowed_actions"][0], "evidence_key": "state"}, "mock-response",
    ))
    adaption_stage.review(predictions, config(), fixture_paths.outputs, offline=False)
    log = read_json(fixture_paths.outputs / "adaption_log.json")
    assert {entry["mode"] for entry in log} >= {"live", "local_fallback"}
    adaption_stage.review(predictions, config(), fixture_paths.outputs, offline=True)
    assert any(entry["mode"] == "cache_hit" for entry in read_json(fixture_paths.outputs / "adaption_log.json"))


def test_end_to_end_acceptance_and_promotion(fixture_paths: RunPaths) -> None:
    predictions, clusters = run(fixture_paths, offline=True)
    by_id = {item["event_id"]: item for item in predictions}
    assert by_id["deer-test"]["species"] == "deer"
    assert by_id["bear-test"]["species"] == "bear"
    assert by_id["elk-test"]["state"] == "novel"
    assert by_id["background"]["state"] == "noise"
    assert by_id["corrupt"]["state"] == "ambiguous"
    statistics = read_json(fixture_paths.outputs / "run.json")["class_gate_statistics"]["image"]
    assert statistics["deer"]["threshold"] < statistics["bear"]["threshold"]
    assert len(clusters) == 1
    assert evaluate(fixture_paths)["primary"]["events"] == 4
    check(fixture_paths, submission=False)
    with pytest.raises(ValueError, match="genuine Adaption API response"):
        check(fixture_paths, submission=True)
    with pytest.raises(ValueError, match="fresh unlabeled"):
        promote(fixture_paths, clusters[0]["cluster_id"], "elk", ["elk-test"])
    promote(fixture_paths, clusters[0]["cluster_id"], "elk", [f"novel-{i}" for i in range(5)])
    updated = {row["event_id"]: row for row in read_json(fixture_paths.outputs / "predictions.json")}
    assert updated["elk-test"]["species"] == "elk"
    run_summary = read_json(fixture_paths.outputs / "run.json")
    assert run_summary["cache"]["computed"] == 0
    assert run_summary["class_gate_statistics"]["image"]["elk"]["validation_events"] == 2
    assert read_json(fixture_paths.outputs / "adaptation_log.json")[0]["action"] == "online_class_growth"
    assert evaluate(fixture_paths)["post_promotion"]["known_events"] == 3


def test_streamlit_dashboard_with_real_artifacts(fixture_paths: RunPaths) -> None:
    run(fixture_paths, offline=True)
    evaluate(fixture_paths)
    app = AppTest.from_string(
        "from pathlib import Path\nfrom dashboard.app import run_dashboard\n"
        "from src.pipeline import RunPaths\n"
        f"run_dashboard(RunPaths(Path({str(fixture_paths.manifest)!r}), Path({str(fixture_paths.cache)!r}), "
        f"Path({str(fixture_paths.outputs)!r}), root=Path({str(fixture_paths.root)!r})))"
    ).run(timeout=20)
    assert not app.exception
    assert app.title[0].value == "Beyond the Canopy"
