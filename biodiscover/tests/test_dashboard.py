"""Exercise all dashboard tabs, filtered artifacts and sandboxed review actions."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.data import Filters, apply_filters, load_dashboard, queue_for
from dashboard.review import apply_review, live_matches
from src import adapt, pipeline
from src.config import Paths, ProjectConfig, get_config

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


@pytest.fixture(scope="module")
def dashboard_fixture(tmp_path_factory) -> ProjectConfig:
    """Publish the pipeline's display artifacts without fitting models."""
    root = tmp_path_factory.mktemp("dashboard")
    config = get_config().model_copy(update={
        "paths": Paths(data=root / "data", cache=root / "cache", outputs=root / "outputs"),
    })
    pipeline.stage_ingest(config, True, dataset=None, holdout_species=0)
    pipeline.stage_train(config, True)
    pipeline.stage_predict(config, True)
    pipeline.stage_cluster(config, True)
    pipeline.stage_explain(config, True)
    return config


def test_all_dashboard_tabs_render_stub_artifacts(dashboard_fixture, monkeypatch):
    root = dashboard_fixture.paths.data.parent
    monkeypatch.setenv("BIODISCOVER_DASHBOARD_ROOT", str(root))
    app = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not app.exception
    assert any("Stub outputs" in message.value for message in app.warning)
    expected = {
        "Overview": ("Observation counts", "Recognised species", "Headline evaluation", "Data audit"),
        "Species recognition": ("Predictions", "Decision evidence"),
        "Acoustic signals": ("Recordings", "Mel-spectrogram", "Detected segments"),
        "Camera traps": ("Camera gallery", "Frame detail"),
        "Unknown clusters": ("Event projection", "Candidate clusters", "Representative media"),
        "Biodiversity and ecology": ("Richness and Shannon diversity", "Site co-occurrence", "Ecological surprises"),
        "Confidence and priorities": ("Confidence by state", "Reliability diagram", "Investigation queue"),
        "Adaptation": ("Unnamed candidates", "Review actions", "Adaptation log", "Before and after promotion"),
    }
    assert [tab.label for tab in app.tabs] == list(expected)
    for tab in app.tabs:
        assert not tab.get("exception"), tab.label
        assert set(expected[tab.label]) <= {entry.value for entry in tab.get("subheader")}
    assert app.tabs[2].get("plotly_chart")
    assert app.tabs[2].get("audio")
    assert app.tabs[3].get("imgs")
    assert app.tabs[4].get("plotly_chart")
    assert not (root / "outputs_live").exists()

    app.sidebar.multiselect(key="filter_state").set_value(["novel"]).run()
    assert not app.exception
    assert any("6 of 40 events" in caption.value for caption in app.caption)
    queue_frames = app.tabs[6].get("arrow_data_frame")
    assert set(queue_frames[0].value["state"]) == {"novel"}


def test_filtered_queue_and_saved_alternatives(dashboard_fixture, monkeypatch):
    root = dashboard_fixture.paths.data.parent
    data = load_dashboard(root)
    view = apply_filters(data, Filters(states=("known",), sites=("ridge",), modalities=("audio", "image")))
    assert view.events
    assert set(view.media["site_id"]) == {"ridge"}
    assert set(queue_for(view)["event_id"]) <= view.events.keys()

    event_id = next(iter(data.predictions))
    ablation = root / "outputs" / "ablation_per_event.parquet"
    pd.DataFrame([{"event_id": event_id, "arm": "audio_only", "state": "known", "species": "blackbird",
                   "confidence": .61, "top_k": '[{"species":"blackbird","prob":0.61}]'}]).to_parquet(ablation)
    monkeypatch.setenv("BIODISCOVER_DASHBOARD_ROOT", str(root))
    try:
        app = AppTest.from_file(str(APP), default_timeout=120).run()
        app.radio(key=f"ablation_{event_id}").set_value("audio").run()
        assert not app.exception
        assert any("confidence 0.61" in item.value for item in app.tabs[1].get("markdown"))
    finally:
        ablation.unlink(missing_ok=True)


def test_review_actions_use_a_live_output_and_model_copy(tmp_path, monkeypatch):
    paths = Paths(data=tmp_path / "data", cache=tmp_path / "cache", outputs=tmp_path / "outputs")
    config = get_config().model_copy(update={"paths": paths})
    monkeypatch.setattr("src.config.get_config", lambda: config)
    paths.data.mkdir()
    paths.manifest.write_bytes(b"fixture manifest")
    paths.outputs.mkdir()
    submitted = paths.outputs / "clusters.json"
    submitted.write_text(json.dumps({"stub": False, "clusters": []}), encoding="utf-8")
    paths.models.mkdir(parents=True)
    model = paths.models / "audio_head.joblib"
    model.write_bytes(b"submitted model")
    observed = []

    def check_config(config):
        assert config.paths.outputs == tmp_path / "outputs_live"
        models = config.paths.models
        assert models == config.paths.outputs / ".models"
        (models / model.name).write_bytes(b"reviewed model")
        (config.paths.outputs / "clusters.json").write_text("reviewed", encoding="utf-8")
        observed.append(config.paths.outputs)

    monkeypatch.setattr(adapt, "promote_cluster", lambda cluster, name, reviewer, config: check_config(config))
    monkeypatch.setattr(adapt, "merge_clusters", lambda cluster, other, config: check_config(config))
    monkeypatch.setattr(adapt, "reject_cluster", lambda cluster, reason, config: check_config(config))
    apply_review(tmp_path, "promote", 1, name="owl", reviewer="tester")
    apply_review(tmp_path, "merge", 1, other=2)
    apply_review(tmp_path, "reject", 1, reason="wind")
    assert len(observed) == 3 and live_matches(tmp_path)
    assert json.loads(submitted.read_text(encoding="utf-8")) == {"stub": False, "clusters": []}
    assert model.read_bytes() == b"submitted model"
