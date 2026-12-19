"""Download bounded BirdCLEF and ENA24 subsets and the ESC-50 archive."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from typing import Any
from urllib.parse import quote

import pandas as pd
import requests
from PIL import Image

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import get_config
from src.ingest.common import AUDIO_SUFFIXES, label_text, safe_relative, stable_id, write_csv
from src.ingest.esc50 import NOISE_CLASSES
from src.logging_utils import configure_logging, get_logger
from src.schema import atomic_write, save_json

LOG = get_logger(__name__)
BIRDCLEF = "birdclef-2024"
COMPETITION_URL = f"https://www.kaggle.com/competitions/{BIRDCLEF}"
ESC_ARCHIVE = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
ENA_METADATA = "https://storage.googleapis.com/public-datasets-lila/ena24/ena24_public.json"
ENA_IMAGES = "https://storage.googleapis.com/public-datasets-lila/ena24/images/"
ENA_SOURCE = "https://lila.science/datasets/ena24detection"
SOURCES = ("birdclef", "esc50", "ena24")


class KaggleSetupNeeded(Exception):
    """The user must configure authentication or accept the competition rules."""


def _copy(source: Path, target: Path) -> None:
    if not target.is_file() or target.stat().st_size != source.stat().st_size:
        atomic_write(target, lambda temporary: shutil.copyfile(source, temporary))


def download_http(url: str, destination: Path) -> None:
    """Resume interrupted public downloads and publish only complete files."""
    if destination.is_file() and destination.stat().st_size:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Accept-Encoding": "identity", "User-Agent": "Biodiscover-Ooty-Hacks/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with requests.get(url, headers=headers, timeout=(15, 45), stream=True) as response:
        if response.status_code == 416 and response.headers.get("Content-Range") == f"bytes */{offset}" and offset:
            partial.replace(destination)
            return
        response.raise_for_status()
        start = 0
        total = None
        if response.status_code == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not match or int(match[1]) != offset:
                raise ValueError(f"Server returned an unexpected resume range for {destination.name}")
            start, total = offset, int(match[3])
        elif response.headers.get("Content-Length", "").isdigit():
            total = int(response.headers["Content-Length"])
        written = start
        next_log = start + 8 * 1024**2
        with partial.open("ab" if start else "wb") as handle:
            for block in response.iter_content(chunk_size=1 << 18):
                handle.write(block)
                written += len(block)
                if written >= next_log:
                    LOG.info("%s %.1f MiB transferred", destination.name, written / 1024**2)
                    next_log += 8 * 1024**2
        if not written or (total is not None and written != total):
            raise OSError(f"Incomplete transfer for {destination.name}. Rerun to resume.")
        partial.replace(destination)


def _kaggle_credentials() -> Path:
    return Path(os.environ.get("KAGGLE_CONFIG_DIR") or Path.home() / ".kaggle") / "kaggle.json"


def _kaggle_api() -> Any:
    if not (_kaggle_credentials().is_file() or os.getenv("KAGGLE_API_TOKEN") or
            (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))):
        raise KaggleSetupNeeded("Kaggle credentials are missing.")
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
    except ImportError as exc:
        raise KaggleSetupNeeded("The Kaggle SDK is missing. Install the project's requirements.txt.") from exc
    except (SystemExit, OSError, ValueError) as exc:
        raise KaggleSetupNeeded("Kaggle authentication could not be configured.") from exc
    return api


def _kaggle_error(exc: Exception) -> None:
    status = getattr(exc, "status", None) or getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
        raise KaggleSetupNeeded("Kaggle denied access. Check the API key and competition rules acceptance.") from exc
    raise RuntimeError(f"Kaggle request failed ({type(exc).__name__}, status={status}).") from exc


def _kaggle_file(api: Any, remote: str, destination: Path) -> None:
    """Use the SDK equivalent of kaggle competitions download -c ... -f FILE."""
    if destination.is_file() and destination.stat().st_size:
        return
    name = safe_relative(remote).name
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as workspace:
        try:
            api.competition_download_file(BIRDCLEF, remote, path=workspace, quiet=True)
        except Exception as exc:
            _kaggle_error(exc)
        files = [file for file in Path(workspace).rglob("*") if file.is_file()]
        direct = next((file for file in files if file.name == name and file.stat().st_size), None)
        if direct:
            _copy(direct, destination)
            return
        archives = [file for file in files if zipfile.is_zipfile(file)]
        if len(archives) == 1:
            with zipfile.ZipFile(archives[0]) as archive:
                candidates = [info for info in archive.infolist()
                              if not info.is_dir() and Path(info.filename).name == name and info.file_size]
                if len(candidates) == 1:
                    _extract(archive, candidates[0], destination)
                    return
        raise RuntimeError(f"Kaggle did not return the individual file {remote!r}. Use --audio-dir with local data.")


def _soundscape_files(api: Any, maximum: int) -> list[str]:
    found = []
    token = None
    tokens = set()
    while len(found) < maximum:
        try:
            page = api.competition_list_files(BIRDCLEF, page_token=token, page_size=100)
        except Exception as exc:
            _kaggle_error(exc)
        if isinstance(page, tuple):
            files, next_token = page
        else:
            files, next_token = page.files, getattr(page, "next_page_token", None)
        for item in files:
            name = item if isinstance(item, str) else (
                item.get("name", "") if isinstance(item, dict) else getattr(item, "name", "")
            )
            if name.startswith("unlabeled_soundscapes/") and Path(name).suffix.casefold() in AUDIO_SUFFIXES:
                if name not in found:
                    found.append(name)
                    if len(found) == maximum:
                        break
        if not next_token or next_token in tokens:
            break
        tokens.add(next_token)
        token = next_token
    return found


def _select_labels(groups: dict[str, list], maximum: int, preferred: list[str], seed: int) -> list[str]:
    first = list(dict.fromkeys(label for label in preferred if label in groups))
    rest = sorted(set(groups) - set(first))
    Random(seed).shuffle(rest)
    return (first + rest)[:maximum]


def _cached_birdclef(base: Path, settings: dict[str, Any]) -> dict[str, Any] | None:
    """Reuse a completed matching selection without reauthenticating or listing Kaggle files."""
    selection = base / "selection.json"
    metadata = base / "train_metadata.csv"
    soundscapes = base / "soundscapes.csv"
    if not all(path.is_file() for path in (selection, metadata, soundscapes)):
        return None
    saved = json.loads(selection.read_text(encoding="utf-8"))
    if saved.get("settings") != settings:
        return None
    audio_rows = pd.read_csv(metadata, dtype=str).to_dict("records")
    scene_names = pd.read_csv(soundscapes, dtype=str)["filename"].tolist()
    if [[row["filename"], row["primary_label"]] for row in audio_rows] != saved["training"] or scene_names != saved["soundscapes"]:
        return None
    files = [base / "train_audio" / safe_relative(row["filename"]) for row in audio_rows]
    files += [base / "unlabeled_soundscapes" / safe_relative(name) for name in scene_names]
    if not all(path.is_file() and path.stat().st_size for path in files):
        return None
    return {**saved["report"], "cache_reused": True}


def download_birdclef(
    raw: Path, *, species: int, clips: int, soundscapes: int, preferred: list[str], seed: int,
    audio_dir: Path | None = None, api: Any = None,
) -> dict[str, Any]:
    """Select metadata rows before fetching individual audio objects."""
    base = raw / "birdclef"
    groups: dict[str, list] = defaultdict(list)
    rng = Random(seed)
    settings = {"species": species, "clips": clips, "soundscapes": soundscapes, "preferred": preferred, "seed": seed}
    if audio_dir is None and (cached := _cached_birdclef(base, settings)) is not None:
        LOG.info("Reusing the completed BirdCLEF subset from disk")
        return cached
    if audio_dir is not None:
        if not audio_dir.is_dir():
            raise FileNotFoundError(f"Local audio directory does not exist: {audio_dir}")
        for directory in sorted(audio_dir.iterdir()):
            label = label_text(directory.name)
            if directory.is_dir() and label and directory.name != "unlabeled_soundscapes":
                for path in sorted(directory.rglob("*")):
                    if path.is_file() and path.suffix.casefold() in AUDIO_SUFFIXES:
                        groups[label].append(path)
        outputs = []
        for label in _select_labels(groups, species, preferred, seed):
            paths = list(groups[label])
            rng.shuffle(paths)
            for source in paths[:clips]:
                name = f"{source.parent.relative_to(audio_dir).as_posix()}/{source.name}"
                relative = safe_relative(name)
                _copy(source, base / "train_audio" / relative)
                outputs.append({"filename": relative.as_posix(), "primary_label": label})
            LOG.info("Local bird audio %s: %s clips", label, min(clips, len(paths)))
        pool = audio_dir / "unlabeled_soundscapes"
        picked = [p for p in sorted(pool.rglob("*")) if p.is_file() and p.suffix.casefold() in AUDIO_SUFFIXES][:soundscapes]
        scene_names = []
        for source in picked:
            name = source.relative_to(pool).as_posix()
            _copy(source, base / "unlabeled_soundscapes" / name)
            scene_names.append(name)
    else:
        api = api or _kaggle_api()
        metadata = base / "provider_train_metadata.csv"
        _kaggle_file(api, "train_metadata.csv", metadata)
        source_data = pd.read_csv(metadata, dtype=str)
        if not {"filename", "primary_label"}.issubset(source_data):
            raise ValueError("BirdCLEF metadata must contain filename and primary_label")
        for row in source_data.to_dict("records"):
            label = label_text(row["primary_label"])
            if label and pd.notna(row["filename"]):
                groups[label].append(row)
        outputs = []
        for label in _select_labels(groups, species, preferred, seed):
            candidates = sorted({row["filename"]: row for row in groups[label]}.values(),
                                key=lambda record: record["filename"])
            rng.shuffle(candidates)
            for record in candidates[:clips]:
                rel = safe_relative(record["filename"])
                if rel.parts[0] == "train_audio":
                    rel = safe_relative("/".join(rel.parts[1:]))
                _kaggle_file(api, f"train_audio/{rel.as_posix()}", base / "train_audio" / rel)
                outputs.append({**record, "filename": rel.as_posix(), "primary_label": label})
            LOG.info("BirdCLEF %s: %s clips", label, min(clips, len(candidates)))
        scene_names = []
        for remote in _soundscape_files(api, soundscapes):
            relative = safe_relative(remote)
            name = safe_relative("/".join(relative.parts[1:])).as_posix()
            _kaggle_file(api, remote, base / "unlabeled_soundscapes" / name)
            scene_names.append(name)
            LOG.info("BirdCLEF unlabeled soundscapes: %s/%s", len(scene_names), soundscapes)
    if not outputs:
        raise ValueError("No labeled audio in the selected BirdCLEF or local subset")
    write_csv(base / "train_metadata.csv", pd.DataFrame(outputs))
    write_csv(base / "soundscapes.csv", pd.DataFrame({"filename": scene_names}))
    report = {
        "source": str(audio_dir.resolve()) if audio_dir else COMPETITION_URL,
        "license": "User-provided media. Verify original terms." if audio_dir else
        "Kaggle competition rules and per-record recording licenses",
        "license_url": None if audio_dir else f"{COMPETITION_URL}/rules",
        "clips": len(outputs), "clips_by_species": dict(sorted(Counter(row["primary_label"] for row in outputs).items())),
        "soundscapes": len(scene_names), "soundscape_limit": soundscapes,
    }
    if audio_dir is None:
        save_json(base / "selection.json", {
            "settings": settings, "report": report, "soundscapes": scene_names,
            "training": [[row["filename"], row["primary_label"]] for row in outputs],
        })
    return report


def _extract(archive: zipfile.ZipFile, member: zipfile.ZipInfo, target: Path) -> None:
    if target.is_file() and target.stat().st_size == member.file_size:
        return

    def write(destination: Path) -> None:
        with archive.open(member) as source, destination.open("wb") as handle:
            shutil.copyfileobj(source, handle)

    atomic_write(target, write)


def download_esc50(raw: Path) -> dict[str, Any]:
    """Keep the original metadata and license and unpack the noise categories."""
    base = raw / "esc50"
    path = base / "ESC-50.zip"
    download_http(ESC_ARCHIVE, path)
    with zipfile.ZipFile(path) as archive:
        by_name = {name: info for info in archive.infolist()
                   if not info.is_dir() and "/" in info.filename
                   for name in [info.filename.split("/", 1)[1]]}
        metadata = by_name.get("meta/esc50.csv")
        if metadata is None:
            raise ValueError("ESC-50 archive does not contain meta/esc50.csv")
        _extract(archive, metadata, base / "meta" / "esc50.csv")
        if "LICENSE" in by_name:
            _extract(archive, by_name["LICENSE"], base / "LICENSE")
        catalog = pd.read_csv(base / "meta" / "esc50.csv")
        selected = catalog[catalog["category"].isin(NOISE_CLASSES)]
        for index, filename in enumerate(selected["filename"], start=1):
            safe = safe_relative(filename)
            _extract(archive, by_name[f"audio/{safe.as_posix()}"], base / "audio" / safe)
            if index % 50 == 0:
                LOG.info("ESC-50 unpacked %s/%s noise clips", index, len(selected))
    return {"source": ESC_ARCHIVE, "license": "CC BY-NC 3.0 (ESC-10 subset CC BY 3.0)",
            "license_url": "https://github.com/karolpiczak/ESC-50/blob/master/LICENSE",
            "clips": len(selected), "classes": selected["category"].value_counts().to_dict()}


def _camera_candidates(document: dict, preferred: list[str], max_classes: int, seed: int) -> dict:
    categories = {item["id"]: label_text(item["name"]) for item in document["categories"]}
    annotations: dict[Any, set[str]] = defaultdict(set)
    for row in document["annotations"]:
        label = categories.get(row["category_id"])
        if label:
            annotations[row["image_id"]].add(label)
    by_label: dict[str, list[dict]] = defaultdict(list)
    for image in document["images"]:
        labels = annotations.get(image["id"], set())
        if not labels and image.get("empty") is True:
            labels = {"empty"}
        if len(labels) == 1 and "human" not in labels:
            label = next(iter(labels))
            by_label[label].append(image)
    def lookup_key(name: str) -> str:
        return re.sub(r"[_-]+", " ", name.casefold())

    available_names = {lookup_key(label): label for label in by_label}
    preferred_names = [available_names.get(lookup_key(label), label) for label in preferred]
    wanted = _select_labels(by_label, max_classes, ["empty", *preferred_names], seed)
    return {label: by_label[label] for label in wanted}


def download_ena24(
    raw: Path, *, maximum_classes: int, images_per_class: int, preferred: list[str], seed: int,
) -> dict[str, Any]:
    """Read the public COCO metadata and fetch only individual selected images."""
    folder = raw / "images"
    index = folder / "ena24_public.json"
    download_http(ENA_METADATA, index)
    document = json.loads(index.read_text(encoding="utf-8"))
    candidates = _camera_candidates(document, preferred, maximum_classes, seed)
    selections = []
    counts: Counter = Counter()
    skipped = 0
    seen_sequences = set()
    for label, images in candidates.items():
        ranked = sorted(images, key=lambda item: stable_id(str(seed), str(item["id"])))
        for image in ranked:
            if counts[label] >= images_per_class:
                break
            sequence = image.get("seq_id") or image.get("sequence_id")
            if sequence and sequence in seen_sequences:
                continue
            source = safe_relative(image["file_name"])
            target = folder / f"ena24-{stable_id(str(image['id']))}{Path(source.name).suffix.casefold()}"
            try:
                download_http(ENA_IMAGES + quote(source.as_posix()), target)
                with Image.open(target) as media:
                    media.verify()
            except requests.HTTPError as exc:
                if exc.response is None or exc.response.status_code != 404:
                    raise
                LOG.warning("Missing ENA24 source image %s", source)
                skipped += 1
                continue
            if sequence:
                seen_sequences.add(sequence)
            selections.append({
                "path": target.name, "label": label, "source_dataset": "ena24",
                "location": image.get("location"), "datetime": image.get("datetime"),
                "sequence_id": sequence, "provider_id": image["id"],
            })
            counts[label] += 1
        LOG.info("ENA24 %s: %s selected images", label, counts[label])
    if not selections:
        raise ValueError("No ENA24 images matched the bounded sample")
    write_csv(folder / "labels.csv", pd.DataFrame(selections))
    return {
        "source": ENA_SOURCE, "metadata": ENA_METADATA, "license": "CDLA-Permissive-1.0",
        "license_url": "https://cdla.dev/permissive-1-0/", "images": len(selections),
        "images_by_class": dict(sorted(counts.items())), "missing_source_images": skipped,
        "public_single_label_classes_available": len(_camera_candidates(document, [], len(document["categories"]), seed)),
        "class_limit": maximum_classes, "images_per_class_limit": images_per_class,
    }


def _manual_steps(reason: str) -> None:
    LOG.warning("%s", reason)
    LOG.info("1. Sign in at %s/rules and accept the BirdCLEF 2024 competition rules.", COMPETITION_URL)
    LOG.info("2. In https://www.kaggle.com/settings open API and choose Create Legacy API Key to download kaggle.json.")
    LOG.info("3. Create the folder if needed and place kaggle.json at %s.", _kaggle_credentials())
    LOG.info("   On macOS or Linux run chmod 600 ~/.kaggle/kaggle.json, or use your KAGGLE_CONFIG_DIR path.")
    LOG.info("4. Rerun python scripts/download_data.py. For local audio pass --audio-dir PATH.")
    LOG.info("   To fetch only public sources run python scripts/download_data.py --sources esc50 ena24.")


def _bounded_int(minimum: int, maximum: int | None = None):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("expected an integer") from exc
        if value < minimum or (maximum is not None and value > maximum):
            raise argparse.ArgumentTypeError(f"expected {minimum} to {maximum}" if maximum else f"expected at least {minimum}")
        return value

    return parse


def main() -> int:
    """Fetch the requested sources and persist a report after each source."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", choices=SOURCES, nargs="+", default=list(SOURCES))
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--audio-dir", type=Path, help="Local directory containing species-named subfolders")
    parser.add_argument("--species", type=_bounded_int(1), default=24)
    parser.add_argument("--clips-per-species", type=_bounded_int(1, 40), default=40)
    parser.add_argument("--soundscapes", type=_bounded_int(0, 200), default=200)
    parser.add_argument("--image-classes", type=_bounded_int(1, 24), default=24)
    parser.add_argument("--images-per-class", type=_bounded_int(1, 60), default=60)
    args = parser.parse_args()
    configure_logging()
    config = get_config()
    raw = args.raw_dir or config.paths.data / "raw"
    map_file = config.paths.data / "species_map.csv"
    mapping = pd.read_csv(map_file) if map_file.is_file() else pd.DataFrame(columns=["audio_label", "image_label"])
    target = raw / "DOWNLOAD_REPORT.json"
    report = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else {"sources": {}}
    for source in dict.fromkeys(args.sources):
        try:
            if source == "birdclef":
                result = download_birdclef(raw, species=args.species, clips=args.clips_per_species,
                                           soundscapes=args.soundscapes, audio_dir=args.audio_dir,
                                           preferred=mapping["audio_label"].tolist(), seed=config.seed)
            elif source == "esc50":
                result = download_esc50(raw)
            else:
                result = download_ena24(raw, maximum_classes=args.image_classes,
                                        images_per_class=args.images_per_class,
                                        preferred=mapping["image_label"].tolist(), seed=config.seed)
        except KaggleSetupNeeded as exc:
            report["sources"][source] = {
                "clips": 0, "soundscapes": 0, **report["sources"].get(source, {}),
                "status": "setup_required", "reason": str(exc), "source": COMPETITION_URL,
                "license": "Kaggle competition rules and per-record recording licenses",
                "license_url": f"{COMPETITION_URL}/rules",
            }
            save_json(target, report)
            _manual_steps(str(exc))
            return 0
        except (ValueError, RuntimeError, OSError, requests.RequestException, zipfile.BadZipFile, KeyError) as exc:
            report["sources"][source] = {
                **report["sources"].get(source, {}), "status": "incomplete", "reason": str(exc),
            }
            save_json(target, report)
            LOG.error("%s failed: %s. Rerun the command to resume.", source, exc)
            return 1
        report["sources"][source] = {"status": "complete", **result}
        save_json(target, report)
    LOG.info("Download report written to %s", target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
