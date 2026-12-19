"""Offline checks for bounded selection and resumable transport."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PIL import Image

from scripts import download_data as data


def test_kaggle_requests_only_selected_files(tmp_path: Path) -> None:
    class Kaggle:
        requested: list[str] = []
        listed = 0

        def competition_download_file(self, competition: str, remote: str, *, path: str, quiet: bool) -> None:
            assert competition == data.BIRDCLEF and quiet
            self.requested.append(remote)
            destination = Path(path) / Path(remote).name
            if remote == "train_metadata.csv":
                destination.write_text("filename,primary_label\na/a1.ogg,a\na/a2.ogg,a\nb/b1.ogg,b\n")
            else:
                with zipfile.ZipFile(destination.with_suffix(".zip"), "w") as archive:
                    archive.writestr(remote, b"mock media bytes")

        def competition_list_files(self, competition: str, *, page_token, page_size: int) -> SimpleNamespace:
            assert competition == data.BIRDCLEF and page_size == 100 and page_token is None
            self.listed += 1
            return SimpleNamespace(files=[SimpleNamespace(name=path) for path in (
                "train_audio/a/a1.ogg", "unlabeled_soundscapes/one.ogg", "unlabeled_soundscapes/two.ogg",
            )], next_page_token=None)

    api = Kaggle()
    report = data.download_birdclef(tmp_path, species=1, clips=1, soundscapes=1, preferred=["a"], seed=42, api=api)
    assert report["clips_by_species"] == {"a": 1} and report["soundscapes"] == 1
    assert api.requested[0] == "train_metadata.csv" and len(api.requested) == 3
    assert api.requested[-1] == "unlabeled_soundscapes/one.ogg"
    table = pd.read_csv(tmp_path / "birdclef" / "train_metadata.csv")
    assert list(table["primary_label"]) == ["a"]
    reused = data.download_birdclef(tmp_path, species=1, clips=1, soundscapes=1, preferred=["a"], seed=42)
    assert reused["cache_reused"] and len(api.requested) == 3 and api.listed == 1


def test_local_subset_copies_species_and_optional_soundscapes(tmp_path: Path) -> None:
    source = tmp_path / "local"
    for filename in ("house crow/one.wav", "house crow/two.wav", "great tit/one.wav",
                     "unlabeled_soundscapes/ambient.wav"):
        path = source / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(filename.encode())
    raw = tmp_path / "raw"
    report = data.download_birdclef(raw, species=1, clips=1, soundscapes=1, preferred=["house crow"],
                                   seed=42, audio_dir=source)
    assert report["clips_by_species"] == {"house crow": 1}
    assert report["soundscapes"] == 1
    assert len(list((raw / "birdclef" / "train_audio").rglob("*.wav"))) == 1


def test_esc50_keeps_provider_metadata_and_only_extracts_allowed_audio(tmp_path: Path, monkeypatch) -> None:
    def fake_fetch(url: str, destination: Path) -> None:
        assert url == data.ESC_ARCHIVE
        destination.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(destination, "w") as archive:
            archive.writestr("ESC-50-master/meta/esc50.csv", "filename,category\nrain.wav,rain\ndog.wav,dog\n")
            archive.writestr("ESC-50-master/audio/rain.wav", b"rain")
            archive.writestr("ESC-50-master/audio/dog.wav", b"dog")
            archive.writestr("ESC-50-master/LICENSE", "test license fixture")

    monkeypatch.setattr(data, "download_http", fake_fetch)
    report = data.download_esc50(tmp_path)
    assert report["clips"] == 1 and report["classes"] == {"rain": 1}
    assert (tmp_path / "esc50/meta/esc50.csv").is_file()
    assert (tmp_path / "esc50/audio/rain.wav").read_bytes() == b"rain"
    assert not (tmp_path / "esc50/audio/dog.wav").exists()


def test_camera_fetch_is_bounded_and_does_not_fetch_people_or_full_bundle(tmp_path: Path, monkeypatch) -> None:
    jpeg = io.BytesIO()
    Image.new("RGB", (16, 16), "brown").save(jpeg, format="JPEG")
    calls = []
    document = {
        "categories": [{"id": 1, "name": "Bird"}, {"id": 2, "name": "Human"}, {"id": 3, "name": "empty"}],
        "images": [{"id": n, "file_name": f"{n}.jpg"} for n in range(5)],
        "annotations": [{"image_id": n, "category_id": v} for n, v in enumerate((1, 1, 2, 3, 3))],
    }

    def fake_fetch(url: str, destination: Path) -> None:
        import json

        calls.append(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if url == data.ENA_METADATA:
            destination.write_text(json.dumps(document))
        else:
            destination.write_bytes(jpeg.getvalue())

    monkeypatch.setattr(data, "download_http", fake_fetch)
    report = data.download_ena24(tmp_path, maximum_classes=2, images_per_class=1, preferred=["bird"], seed=42)
    assert report["images_by_class"] == {"bird": 1, "empty": 1}
    assert len(calls) == 3 and calls[0] == data.ENA_METADATA
    assert all(url.startswith(data.ENA_IMAGES) and not url.endswith("2.jpg") for url in calls[1:])


def test_download_resumes_a_partial_object(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "media"
    target.with_suffix(".part").write_bytes(b"abc")

    class Response:
        status_code = 206
        headers = {"Content-Range": "bytes 3-5/6"}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def raise_for_status(self):
            return None

        def iter_content(self, *, chunk_size):
            yield b"def"

    def get(url, *, headers, timeout, stream):
        assert headers["Range"] == "bytes=3-" and stream
        return Response()

    monkeypatch.setattr(data.requests, "get", get)
    data.download_http("https://example.test/object", target)
    assert target.read_bytes() == b"abcdef"
    assert not target.with_suffix(".part").exists()
