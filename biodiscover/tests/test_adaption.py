"""Use isolated SDK doubles to test spending, cache reuse and scientific safeguards."""

from __future__ import annotations

import io
import json
import shutil
import tarfile
from pathlib import Path
from types import SimpleNamespace as Obj

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import adapt, adaption_stage, vision
from src.adaption_knowledge import CONTROLS, load_species_seed, publish_facts, run_species_knowledge
from src.adaption_stage import COLUMN_MAPPING, RECIPE, AdaptionStage
from src.config import Paths, ProjectConfig, get_config
from src.classify import load_image_head
from src.evaluate import compare_image_heads
from src.ingest.common import manifest_frame, media_row
from src.schema import ClusterRecord, save_json


@pytest.fixture
def config(tmp_path: Path) -> ProjectConfig:
    """Keep mocked jobs, test exports and credentials out of repository artifacts."""
    root = tmp_path / "data"
    root.mkdir()
    shutil.copyfile(get_config().paths.data / "species_map.csv", root / "species_map.csv")
    return get_config().model_copy(update={
        "paths": Paths(data=root, cache=tmp_path / "cache", outputs=tmp_path / "outputs"),
    })


class FakeSDK:
    """Minimal test double matching the inspected Adaption SDK methods."""

    def __init__(self, estimate: float = 0.5) -> None:
        self.datasets = self
        self.estimate = estimate
        self.calls = []
        self.uploaded = None

    def upload_file(self, path, *, name):
        self.calls.append(("upload", name))
        self.uploaded = pd.read_csv(path, keep_default_na=False)
        return Obj(dataset_id="test-source")

    def get_status(self, dataset_id):
        return Obj(status="awaiting_input" if dataset_id == "test-source" else "succeeded", row_count=1)

    def adapt(self, dataset_id, *, estimate, **options):
        self.calls.append(("estimate" if estimate else "launch", options["job_specification"]["idempotency_key"]))
        return Obj(estimate=estimate, estimated_credits_consumed=self.estimate,
                   estimated_minutes=0.1, run_id=None if estimate else "test-run",
                   dataset_id=None if estimate else "test-output")

    def get_evaluation(self, dataset_id):
        return Obj(status="succeeded", quality=Obj(score_before=2.0, score_after=2.1))

    def download(self, dataset_id, *, file_format):
        assert file_format == "parquet"
        parquet = io.BytesIO()
        export = self.uploaded.assign(enhanced_completion=json.dumps({
            "value": "Fixture description for tests", "source_url": "https://example.test/reference",
        }))
        export.to_parquet(parquet, index=False)
        payload = io.BytesIO()
        with tarfile.open(fileobj=payload, mode="w:gz") as bundle:
            member = tarfile.TarInfo("part-00000.parquet")
            member.size = len(parquet.getvalue())
            bundle.addfile(member, io.BytesIO(parquet.getvalue()))
        return io.BytesIO(payload.getvalue())


def frame(config: ProjectConfig) -> pd.DataFrame:
    """Select the first habitat prompt from the editable seed grid."""
    questions = load_species_seed(config)
    return questions.loc[questions["field"] == "habitat"].head(1)


def test_estimate_over_budget_never_launches(config: ProjectConfig) -> None:
    sdk = FakeSDK(estimate=2.0)
    stage = AdaptionStage(config, client=sdk)
    output = stage.execute(frame(config), COLUMN_MAPPING, CONTROLS, RECIPE, "pilot")
    assert output.status == "estimate_over_budget" and output.mode == "skipped"
    assert [name for name, _ in sdk.calls] == ["upload", "estimate"]
    log = json.loads(stage.log.read_text(encoding="utf-8"))
    assert log[-1]["status"] == "estimate_over_budget"
    assert any(entry["estimate"] and entry["estimate"]["credits"] == 2 for entry in log)


def test_exact_cache_replay_and_verified_facts_stay_unverified(config: ProjectConfig, monkeypatch) -> None:
    monkeypatch.setattr(adaption_stage, "_key", lambda: None)
    sdk = FakeSDK()
    pilot = frame(config)
    api = AdaptionStage(config, client=sdk)
    result = api.execute(pilot, COLUMN_MAPPING, CONTROLS, RECIPE, "pilot")
    assert result.mode == "live" and result.path.is_file()
    assert [action for action, _ in sdk.calls] == ["upload", "estimate", "launch"]
    assert sdk.calls[1][1] == sdk.calls[2][1]
    publish_facts(config, pilot, result)
    facts = pd.read_csv(config.paths.data / "habitat_facts.csv")
    assert len(facts) == 1 and facts.iloc[0]["source"] == "adaption"
    assert not facts.iloc[0]["verified"] and facts.iloc[0]["weight"] <= 0.05
    offline = AdaptionStage(config).execute(pilot, COLUMN_MAPPING, CONTROLS, RECIPE, "pilot")
    assert offline.mode == "cached" and offline.path == result.path
    log = json.loads(api.log.read_text(encoding="utf-8"))
    assert log[-1]["credits_used"] == 0
    assert any(row["run_id"] == "test-run" and row["quality_after"] == 2.1 for row in log)


def test_api_failure_replays_compatible_cache(config: ProjectConfig) -> None:
    pilot = frame(config)
    prior = AdaptionStage(config, client=FakeSDK()).execute(pilot, COLUMN_MAPPING, CONTROLS, RECIPE, "pilot")

    class FailingSDK(FakeSDK):
        def upload_file(self, *args, **kwargs):
            raise RuntimeError("remote failure")

    retry = AdaptionStage(config, client=FailingSDK())
    result = retry.execute(pilot, COLUMN_MAPPING, {**CONTROLS, "length": "minimal"}, RECIPE, "pilot")
    assert result.mode == "cached" and result.path == prior.path
    log = json.loads(retry.log.read_text(encoding="utf-8"))
    assert log[-2]["mode"] == "live" and log[-2]["status"] == "failed"
    assert log[-1]["mode"] == "cached" and log[-1]["reason"] == "RuntimeError"


def test_missing_key_keeps_seed_answers_blank(config: ProjectConfig, monkeypatch) -> None:
    monkeypatch.setattr(adaption_stage, "_key", lambda: None)
    result = run_species_knowledge(config)
    seed = load_species_seed(config)
    assert len(seed) == 72 and not seed["completion"].str.strip().any()
    assert result.status == "missing_api_key" and result.mode == "skipped"
    assert not (config.paths.data / "adaption" / "species_knowledge_adapted.parquet").exists()
    assert pd.read_csv(config.paths.outputs / "adaption_review.csv").empty


def test_export_failure_resumes_existing_run_without_a_second_launch(config: ProjectConfig) -> None:
    class DelayedExport(FakeSDK):
        broken = True

        def download(self, dataset_id, *, file_format):
            if self.broken:
                raise RuntimeError("test export unavailable")
            return super().download(dataset_id, file_format=file_format)

    sdk = DelayedExport()
    stage = AdaptionStage(config, client=sdk)
    pilot = frame(config)
    pending = stage.execute(pilot, COLUMN_MAPPING, CONTROLS, RECIPE, "pilot")
    assert pending.mode == "skipped" and pending.job.run_id == "test-run"
    sdk.broken = False
    finished = AdaptionStage(config, client=sdk).execute(pilot, COLUMN_MAPPING, CONTROLS, RECIPE, "pilot")
    assert finished.mode == "live" and finished.path.is_file()
    assert [name for name, _ in sdk.calls].count("launch") == 1


def test_ablation_measures_the_same_events_and_excludes_text_only_holdouts() -> None:
    img = np.array
    train = {"a": [img([1, 0, 0])], "b": [img([0, 1, 0])]}
    test = [("a", img([1, 0, 0])), ("b", img([0, 1, 0])), ("held", img([0, 0, 1]))]
    text = {"a": img([1, 0, 0]), "held": img([0, 0, 1])}
    result = compare_image_heads(train, test, text, all_training_labels={"a", "b"}, blend_weight=0.15)
    assert result["status"] == "measured" and result["support"]["text_blended_classes"] == ["a"]
    assert result["support"]["heldout_test_events"] == 1
    assert result["without_adaption"] == result["with_adaption"] == {
        "few_shot_accuracy": 1.0, "heldout_novelty_auroc": 1.0,
    }


def test_promotion_refits_existing_image_vectors_and_queues_the_provider(config: ProjectConfig, monkeypatch) -> None:
    rows = [media_row(config.paths.data / f"{i}.png", "camera", str(i), "image", None, "unlabeled",
                      altitude_m=400 + i) for i in range(4)]
    ids = [row["event_id"] for row in rows]
    for i in range(len(rows)):
        Image.new("RGB", (32, 32), "gray").save(config.paths.data / f"{i}.png")
    manifest_frame(rows).to_parquet(config.paths.manifest, index=False)
    vector = np.zeros(512, dtype=np.float32)
    vector[1] = 1
    monkeypatch.setattr(vision, "encode_images", lambda images, _: np.tile(vector, (len(images), 1)))
    monkeypatch.setattr(vision, "_text_vectors", lambda prompts, _: np.tile(vector, (len(prompts), 1)))
    vision.embed_images(config=config)
    existing = np.zeros(512)
    existing[0] = 1
    save_json(config.paths.heads / "image_prototypes.json", {
        "encoder": vision.image_encoder_id(config), "prototypes": {"old class": existing.tolist()},
    })
    cluster = ClusterRecord(
        cluster_id=7, size=4, member_event_ids=ids, centroid_2d=(0, 0), mean_novelty=0.8,
        sites=["site"], habitats=["woodland"], representative_ids=ids[:2], status="unnamed", name=None,
    )
    save_json(config.paths.outputs / "clusters.json", {"stub": False, "clusters": [cluster.model_dump(mode="json")]})
    submitted = []
    monkeypatch.setattr(adapt.WORKER, "submit", lambda *args: submitted.append(args))
    adapt.promote_cluster(cluster, "New Class", ids, config)
    head = load_image_head(config)
    point = np.zeros(512)
    point[1] = 1
    assert max(head.scores(point), key=head.scores(point).get) == "new class"
    queued = json.loads((config.paths.outputs / "adaption_queue" / "7.json").read_text(encoding="utf-8"))
    assert len(submitted) == 1 and queued["status"] == "pending"
    assert queued["context"]["altitudes_m"] == [400, 401, 402, 403]
