"""Check split isolation, calibrated species heads and novelty decisions."""

from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from scripts.adaptation_demo import run_demo
from scripts.holdout_experiment import run_experiment
from src import adapt, audio, vision
from src.classify import fit_head, load_head, pool_probabilities, predict_events, predict_proba, train_heads
from src.config import Paths, get_config
from src.cluster import COORDINATE_SCHEMA, _shared_cosine, build_cluster, save_coordinates
from src.novelty import decide_state, fit_gate, fit_thresholds, load_gate, predict_open_set
from src.schema import ClusterRecord, Prediction, State, save_json, save_predictions, validate_manifest


def test_threshold_support_and_pooled_fallback() -> None:
    config = get_config()
    low = np.linspace(0.1, 0.4, 20)
    high = np.linspace(0.5, 0.9, 10)
    thresholds = fit_thresholds({"common": low, "exactly_ten": high, "rare": [0.7] * 9, "absent": []}, config)
    assert thresholds.for_class("common") == low[18]
    assert thresholds.for_class("exactly_ten") == high[-1]
    assert thresholds.per_class["rare"].low_support
    assert thresholds.per_class["rare"].support == 9
    assert thresholds.per_class["absent"].low_support
    assert thresholds.for_class("rare") == thresholds.for_class("absent") == thresholds.global_threshold
    assert thresholds.for_class("common", adaptive=False) == thresholds.global_threshold
    assert thresholds.for_class("unseen") == thresholds.global_threshold


@pytest.mark.parametrize(
    ("noise", "score", "probs", "expected"),
    [
        (True, float("nan"), [], (State.NOISE, "noise_gate")),
        (True, 0.9, [0.91, 0.09], (State.NOISE, "noise_gate")),
        (False, 0.71, [0.51, 0.49], (State.NOVEL, "high_novelty")),
        (False, 0.70, [0.51, 0.49], (State.AMBIGUOUS, "borderline")),
        (False, 0.67, [0.96, 0.04], (State.AMBIGUOUS, "borderline")),
        (False, 0.40, [0.51, 0.49], (State.AMBIGUOUS, "low_margin")),
        (False, 0.40, [0.05, 0.85, 0.10], (State.KNOWN, "ok")),
    ],
)
def test_state_priority(noise, score, probs, expected) -> None:
    assert decide_state(noise, score, 0.70, probs, borderline_margin=0.05, probability_margin=0.10) == expected


def test_pooling_blends_and_renormalizes_recordings() -> None:
    probs = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.2, 0.3, 0.5]])
    pooled = pool_probabilities(probs, [2, 1], 0.5)
    blended = np.array([0.65, 0.55, 0.1])
    np.testing.assert_allclose(pooled[0], blended / blended.sum())
    np.testing.assert_allclose(pooled[1], probs[2])


def test_single_site_low_snr_cluster_is_an_environmental_artifact() -> None:
    ids = [f"injected-weather-{i}" for i in range(5)]
    rows = pd.DataFrame([{"event_id": event, "id": event, "path": f"{event}.wav", "site_id": "ridge",
                          "habitat": "forest", "modality": "audio", "quality_flags": []} for event in ids])
    positions = pd.DataFrame({"event_id": ids, "x": np.arange(5) * 0.01, "y": 0.0})
    predictions = {event: Prediction(event_id=event, state=State.NOVEL, species=None, confidence=0.2, top_k=[],
                   novelty_score=0.9, cluster_id=-1, modalities_used=["audio"], modality_weights={"audio": 1, "image": 0},
                   quality={"audio_snr_db": -8.0, "image_blur": None, "image_occlusion": None},
                   eco_plausibility=0.5, conflict=False, explanation="Synthetic environmental cluster",
                   investigation_priority=0.9, evidence={"audio_segments": [], "image_boxes": []}) for event in ids}
    candidate = build_cluster(1, positions, rows, predictions, get_config(), {}, {})
    assert candidate.environmental_artifact
    assert candidate.artifact_reasons == ["quality:low_snr", "site:ridge"]
    assert candidate.representative_ids[0] == ids[2]


def test_missing_image_does_not_reduce_shared_audio_similarity() -> None:
    audio_only = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    paired = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    assert _shared_cosine(audio_only, paired, 2) == pytest.approx(0)


@pytest.fixture(scope="module")
def cached_demo(tmp_path_factory: pytest.TempPathFactory):
    """Generate actual cache artifacts with known geometry and a loud noise window."""
    root = tmp_path_factory.mktemp("open-set")
    config = get_config().model_copy(update={
        "paths": Paths(data=root / "data", cache=root / "cache", outputs=root / "outputs"),
    })
    config.paths.data.mkdir()
    rng = np.random.default_rng(2026)
    samples, vectors = [], {}
    for modality, species, (split, count) in product(("image", "audio"), range(6),
                                                    (("train", 9), ("val", 11), ("test", 8))):
        for i in range(count):
            event = f"demo-{species}-{split}-{i}"
            record_id = f"{modality}-{event}"
            source = config.paths.data / f"{record_id}.fixture"
            source.write_bytes(b"synthetic media fingerprint")
            samples.append({"id": record_id, "event_id": event, "modality": modality, "path": str(source),
                            "label": f"demo-species-{species}", "split": split, "site_id": None, "timestamp": None,
                            "lat": None, "lon": None, "altitude_m": None, "habitat": None, "season": None,
                            "source_dataset": "fixture:embeddings", "synthetic_pairing": True, "quality_flags": []})
            vector = np.zeros(vision.DIMENSION)
            vector[species] = 1
            vector[:18] += rng.normal(scale=0.02 + 0.015 * species, size=18)
            vectors[record_id] = vision.unit(vector)
    manifest = pd.DataFrame(samples)
    manifest.to_parquet(config.paths.manifest, index=False)
    audio_windows, image_quality = [], []
    for row in validate_manifest(manifest):
        if row.modality == "image":
            source = Path(row.path)
            stat = source.stat()
            vision._save_cache(row, config, vision.image_encoder_id(config), source, [stat.st_size, stat.st_mtime_ns],
                               np.tile(vectors[row.id], (6, 1)), {})
            image_quality.append({"id": row.id, "p_empty": 0.01, "zero_shot_p_animal": 0.99,
                                  "encoder": vision.image_encoder_id(config)})
            continue
        for index in (0, 1):
            path = config.paths.embeddings / "audio" / f"{row.id}_{index}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            vector = vectors[row.id].copy()
            if index:
                vector[22] = 100
            np.save(path, vector, allow_pickle=False)
            audio_windows.append({"id": row.id, "scope": "window", "window_index": index, "encoder": "fixture-audio",
                                  "fingerprint": audio._fingerprint(row, config), "embedding_path": str(path),
                                  "spectral_flatness": float(index), "low_frequency_ratio": float(index),
                                  "snr_db": 10.0, "silence_ratio": 0.0})
    quality = config.paths.cache / "quality"
    quality.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audio_windows).to_parquet(quality / "audio.parquet", index=False)
    pd.DataFrame(image_quality).to_parquet(quality / "image.parquet", index=False)
    return config, manifest


def test_head_and_gate_round_trip_with_audio_noise_exclusion(cached_demo) -> None:
    config, manifest = cached_demo
    with threadpool_limits(limits=2):
        artifact = fit_head("audio", config)
        gate = fit_gate("audio", config)
    assert artifact.is_file() and gate.model.pca.n_samples_ == 6 * 9
    head = load_head("audio", config)
    assert head.pca.n_samples_ == 6 * 9  # Exactly one of two windows survived per recording.
    assert load_gate("audio", config).model.fit_id == head.fit_id
    record = manifest.loc[(manifest["split"] == "test") & (manifest["modality"] == "audio"), "id"].iloc[0]
    probabilities = predict_proba("audio", [record, "missing", record], config)
    assert probabilities.index.tolist() == [record, "missing", record]
    assert probabilities.iloc[0].sum() == pytest.approx(1)
    assert probabilities.iloc[1].isna().all()
    assert probabilities.iloc[2].equals(probabilities.iloc[0])
    scored = predict_open_set("audio", [record, "missing"], config)
    assert 0 <= scored.loc[record, "novelty_score"] <= 1
    assert scored.loc["missing", "state"] is None
    thresholds = json.loads((config.paths.models / "thresholds.json").read_text(encoding="utf-8"))
    assert len(thresholds["audio"]["per_class"]) == 6


def test_run_holdout_experiment(cached_demo, capsys) -> None:
    config, _ = cached_demo
    report = run_experiment(config)
    assert report["fixture"]
    assert len({tuple(draw["heldout_species"]) for draw in report["draws"]}) == 3
    for draw in report["draws"]:
        assert set(draw["clustering"]) == {"without_ssl", "with_ssl"}
        for result in draw["clustering"].values():
            assert all(result[key] is not None for key in ("silhouette", "ari", "nmi", "purity"))
        for modality in ("audio", "image"):
            result = draw["modalities"][modality]
            assert not set(draw["heldout_species"]) & set(result["known_classes"])
            assert result["calibration"]["validation_samples"] == 4 * 11
            assert result["heldout_test_samples"] == 16
            assert result["known_test_samples"] == 32
            assert result["auroc"] > 0.85
            assert 0 <= result["recall_at_5pct_fpr"] <= 1
            assert result["validation_tuning"]["status"] == "measured"
    output = capsys.readouterr().out
    assert "Validation ECE" in output and "macro-F1" in output
    assert "recall@5%FPR" in output and "adaptive" in output and "global" in output
    assert (config.paths.outputs / "holdout_results.json").is_file()
    assert (config.paths.outputs / "holdout_experiment" / "figures" / "novelty_histogram.png").is_file()


def test_adaptation_demo_preserves_old_accuracy_and_scores_unseen_events(cached_demo) -> None:
    import pyarrow.parquet as pq

    config, _ = cached_demo
    report = run_demo(config)
    assert report["fixture"] and report["meets_acceptance"]
    assert report["novel_before_promotion"] > 0 and report["known_after_promotion"] > 0
    assert report["cluster_status"] == "promoted" and abs(report["forgetting_delta_points"]) < 2
    work = config.paths.outputs / "adaptation_demo"
    payload = json.loads((work / "clusters.json").read_text(encoding="utf-8"))
    clusters = [ClusterRecord.model_validate(item) for item in payload["clusters"]]
    candidate = next(item for item in clusters if item.cluster_id == report["cluster_id"])
    assert candidate.status == "promoted"
    assert not set(candidate.member_event_ids) & set(report["reserved_test_event_ids"])
    assert not (set(report["promotion"]["reviewed_events"]) & set(report["reserved_test_event_ids"]))
    assert pq.read_schema(work / "embedding_2d.parquet").equals(COORDINATE_SCHEMA, check_metadata=False)
    positions = pd.read_parquet(work / "embedding_2d.parquet").set_index("event_id")
    assert positions.index.is_unique and positions.loc[candidate.member_event_ids, "state"].eq("known").all()
    assert (config.paths.figures / "adaptation_before_after.png").is_file()


def test_merge_and_reject_update_candidate_links(tmp_path) -> None:
    config = get_config().model_copy(update={"paths": Paths(data=tmp_path / "data", cache=tmp_path / "cache",
                                                             outputs=tmp_path / "outputs")})
    ids = [f"candidate-{i}" for i in range(6)]
    manifest = pd.DataFrame([{
        "event_id": event, "id": event, "path": f"{event}.wav", "modality": "audio", "label": None,
        "split": "unlabeled", "site_id": None, "timestamp": None, "lat": None, "lon": None,
        "altitude_m": None, "habitat": None, "season": None, "source_dataset": "fixture:review",
        "synthetic_pairing": False, "quality_flags": [],
    } for event in ids])
    coordinates = pd.DataFrame({"event_id": ids, "x": np.arange(6, dtype=float), "y": 0.0, "has_audio": True,
                                "has_image": False, "state": "novel", "cluster_id": [0] * 3 + [1] * 3})
    predictions = {
        event: Prediction(event_id=event, state=State.NOVEL, species=None, confidence=0.2, top_k=[],
                          novelty_score=0.9, cluster_id=i // 3, modalities_used=["audio"],
                          modality_weights={"audio": 1, "image": 0}, explanation="Candidate fixture",
                          quality={"audio_snr_db": 12, "image_blur": None, "image_occlusion": None},
                          eco_plausibility=0.5, conflict=False, investigation_priority=0.9,
                          evidence={"audio_segments": [], "image_boxes": []})
        for i, event in enumerate(ids)
    }
    config.paths.data.mkdir()
    manifest.to_parquet(config.paths.manifest, index=False)
    save_coordinates(coordinates, config.paths.outputs / "embedding_2d.parquet")
    save_predictions(list(predictions.values()), config.paths.outputs)
    groups = [build_cluster(i, rows, manifest, predictions, config, {}, {}).model_dump(mode="json")
              for i, rows in coordinates.groupby("cluster_id")]
    save_json(config.paths.outputs / "clusters.json", {"stub": False, "clusters": groups})
    merged = adapt.merge_clusters(0, 1, config)
    assert merged.member_event_ids == ids and merged.centroid_2d == (2.5, 0.0)
    assert pd.read_parquet(config.paths.outputs / "embedding_2d.parquet")["cluster_id"].eq(0).all()
    rejected = adapt.reject_cluster(0, "Repeated machinery", config)
    assert rejected.status == "rejected" and rejected.rejection_reason == "Repeated machinery"
    rows = json.loads((config.paths.outputs / "predictions.json").read_text(encoding="utf-8"))["predictions"]
    assert all(row["cluster_id"] == -1 for row in rows)


def test_event_inference_uses_both_calibrated_heads(cached_demo) -> None:
    config, manifest = cached_demo
    config = config.model_copy(update={"fusion": config.fusion.model_copy(update={"min_validation": 100})})
    with threadpool_limits(limits=2):
        train_heads(manifest, config)
        predictions = predict_events(manifest, config)
    paired = [item for item in predictions if item.state == State.KNOWN]
    assert paired
    assert all(item.modalities_used == ["audio", "image"] for item in paired)
    assert all(item.top_k_fused == item.top_k_final for item in paired)
    assert all(sum(item.modality_weights.model_dump().values()) == pytest.approx(1) for item in paired)
    assert (config.paths.models / "fusion_reliability.json").is_file()


def test_grading_report_refits_three_holdouts_and_validates_figures(cached_demo, tmp_path):
    from src.evaluate import run_grading
    from src.evaluation_figures import validate_report

    config, _ = cached_demo
    paths = config.paths.model_copy(update={"outputs": tmp_path / "grading"})
    config = config.model_copy(update={"paths": paths})
    report = run_grading(config, fast=True)
    assert report["system"]["status"] == "fixture"
    assert report["system"]["draws_scored"]["value"] == 3
    assert report["system"]["reproducibility_check"]["value"] is True
    assert report["known_species_recognition"]["fused"]["top_1"]["n"] == 3
    assert report["unknown_detection"]["auroc"]["n"] == 3
    assert report["clustering_quality"]["injected_artifact_caught"]["value"] is True
    assert report["noise_and_uncertainty"]["degradation"]["audio_snr"]["5"]["top_1"]["value"] is None
    assert validate_report(paths.outputs) == report
