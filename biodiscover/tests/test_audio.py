"""Test the audio cache, signal diagnostics and source-disjoint noise head."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import wavfile

from src import audio
from src.audio_signal import SAMPLE_RATE, audio_quality, iter_windows
from src.config import Paths, get_config
from src.ingest.common import manifest_frame, media_row
from src.noise import fit_noise_classifier, predict_noise, rule_flags, white_noise
from src.schema import AudioSegment, validate_manifest


@pytest.fixture
def config(tmp_path: Path):
    """Use isolated manifests, outputs and model caches."""
    return get_config().model_copy(update={
        "paths": Paths(data=tmp_path / "data", cache=tmp_path / "cache", outputs=tmp_path / "outputs"),
    })


def test_fixed_hop_padding_keeps_original_times(config) -> None:
    short = np.arange(8000, dtype=np.float32)
    start, end, padded = next(iter_windows(short, config.audio))
    assert (start, end, len(padded)) == (0, 8000, 160000)
    assert np.array_equal(padded[8000:16000], short)
    long = np.zeros(6 * SAMPLE_RATE, dtype=np.float32)
    windows = list(iter_windows(long, config.audio))
    assert [(a / SAMPLE_RATE, b / SAMPLE_RATE) for a, b, _ in windows] == [(0, 5), (2.5, 6)]


def test_audio_cache_reuses_windows_and_flags_zero_byte_audio(config, monkeypatch, caplog) -> None:
    config.paths.data.mkdir(parents=True)
    good = config.paths.data / "valid.wav"
    bad = config.paths.data / "zero.ogg"
    samples = (4000 * np.sin(np.arange(2400) / 23)).astype(np.int16)
    wavfile.write(good, 16000, np.stack([samples, samples], axis=1))
    bad.touch()
    frame = manifest_frame([media_row(good, "birdclef-2024", "one", "audio", "a"),
                            media_row(bad, "birdclef-2024", "two", "audio", "a")])
    frame["source_dataset"] = "fixture:birdclef-2024"
    frame.to_parquet(config.paths.manifest, index=False)

    class FixtureEncoder:
        batches = 0

        def encode(self, waveform):
            self.batches += 1
            assert waveform.shape[1] == 160000
            return np.ones((len(waveform), 2048)), np.full((len(waveform), 527), 0.25)

    fake = FixtureEncoder()
    monkeypatch.setattr(audio, "load_encoder", lambda *_: fake)
    monkeypatch.setattr(audio, "concurrent_onsets", lambda *_: False)
    with caplog.at_level("INFO"):
        ids, table, aggregates = audio.embed_audio(config=config)
        ids_again, replay, replay_vectors = audio.embed_audio(config=config)
    assert fake.batches == 1 and len(ids) == 1 and ids_again == ids
    assert len(table) == len(replay) == 1 and table.iloc[0]["end_s"] == pytest.approx(0.15)
    assert aggregates.shape == (1, 4096) and np.array_equal(replay_vectors, aggregates)
    assert np.load(table.iloc[0]["audioset_path"]).shape == (1, 527)
    assert "Audio cache hits 1/1 usable recordings (100.0%)" in caplog.text
    quality = pd.read_parquet(audio.quality_path(config))
    bad_id = frame.iloc[1]["id"]
    flagged = quality.loc[quality["id"] == bad_id].iloc[0]
    assert {"corrupt_media", "zero_length"} <= set(flagged["quality_flags"])


def test_rolling_snr_tracks_white_noise_on_a_reference_signal(config) -> None:
    time = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
    wave = (0.4 * np.sin(2 * np.pi * 1800 * time) * ((time % 0.4) < 0.12)).astype(np.float32)
    estimates = []
    for snr in (20, 10, 5):
        degraded = white_noise(wave, snr, np.random.default_rng(7))
        actual = 10 * np.log10(np.mean(wave ** 2) / np.mean((degraded - wave) ** 2))
        assert actual == pytest.approx(snr, abs=0.01)
        estimates.append(audio_quality(degraded, config.audio)["snr_db"])
    assert estimates[0] > estimates[1] > estimates[2]


def test_noise_report_holds_out_entire_esc50_source_groups(config) -> None:
    config.paths.data.mkdir(parents=True)
    records, windows = [], []
    for index, (source, label, split, group, value) in enumerate([
        ("esc50", "noise:rain", "train", "rain-train", -1),
        ("esc50", "noise:wind", "train", "shared", -1),
        ("esc50", "noise:wind", "test", "shared", -1),
        ("birdclef-2024", "bird", "train", None, 1),
        ("birdclef-2024", "bird", "test", None, 1),
    ]):
        flags = [f"esc50_source_clip:{group}"] if group else []
        path = config.paths.data / f"{index}.npy"
        np.save(path, np.array([value, 0.0]))
        row = media_row(config.paths.data / f"{index}.wav", source, str(index), "audio", label, split,
                        quality_flags=flags)
        records.append(row)
        windows.append({"id": row["id"], "event_id": row["event_id"], "window_index": 0, "encoder": "test",
                        "embedding_path": str(path), "start_s": 0.0, "end_s": 5.0, "snr_db": -1,
                        "spectral_flatness": 0.7, "low_frequency_ratio": 0.4, "overlap_candidate": False})
    table = pd.DataFrame(windows)
    head, report = fit_noise_classifier(table, validate_manifest(manifest_frame(records)), config)
    assert head is not None and report["training_sources"] == 2
    assert report["confusion_matrix"] == [[1, 0], [0, 1]]
    chosen = table.iloc[[-1]]
    row = windows[-1]
    predictions, evidence = predict_noise(chosen, head, config, {(row["id"], 0): {"owl": 0.8, "crow": 0.8}})
    assert set(rule_flags(row, config)) == {"low_quality", "possible_wind_or_rain"}
    assert predictions.iloc[0]["p_biological"] > 0.5
    assert evidence[0]["biological_fraction"] == 1.0 and evidence[0]["biological_windows"] == [0]
    segment = AudioSegment.model_validate(evidence[0]["evidence"]["audio_segments"][0])
    assert segment.kind == "overlap" and segment.label is None
