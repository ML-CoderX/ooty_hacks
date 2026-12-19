"""Acquire the small, attributed scientific demo inventory.

The NACTI CSV metadata archive must be downloaded separately. Only the initial
compressed prefix is needed to select the Colorado camera-trap subset.
"""

from __future__ import annotations

import argparse
import csv
import io
import logging
import re
import struct
import subprocess
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import requests
from PIL import Image, ImageOps
from scipy.io.wavfile import write

from src.io import ROOT, atomic_write, digest, key, read_json, write_json

LOG = logging.getLogger(__name__)
DEMO = ROOT / "data" / "demo"
NACTI = "https://storage.googleapis.com/public-datasets-lila/nacti-unzipped/"
NACTI_INFO = "https://lila.science/datasets/nacti"
COMMONS = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "BeyondTheCanopy/1.0 (Ooty Hacks biodiversity demo; media attribution retained)"}
SLOTS = ["train"] * 4 + ["val"] * 2 + ["test"] * 2


def _request(url: str, **kwargs: Any) -> requests.Response:
    for attempt in range(3):
        try:
            result = requests.get(url, headers=HEADERS, timeout=(15, 30), **kwargs)
            if result.status_code == 429 and attempt < 2:
                retry_after = result.headers.get("Retry-After", "10")
                if retry_after.isdecimal() and int(retry_after) <= 30:
                    time.sleep(max(1, int(retry_after)))
                    continue
            result.raise_for_status()
            return result
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            if attempt == 2:
                raise
            LOG.warning("Retrying a timed-out public data download.")
            time.sleep(1 + attempt)
    raise RuntimeError("Unreachable download retry state.")


def _camera_candidates(archive: Path) -> dict[str, list[dict[str, str]]]:
    with archive.open("rb") as handle:
        header = struct.unpack("<4s5H3I2H", handle.read(30))
        if header[0] != b"PK\x03\x04" or header[3] != 8:
            raise ValueError("Expected the published deflated NACTI CSV archive.")
        handle.read(sum(header[-2:]))
        decoded = zlib.decompressobj(-15).decompress(handle.read(1_200_000))
    records = csv.DictReader(decoded.decode("utf-8").rsplit("\n", 1)[0].splitlines())
    selected: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in records:
        if row["name"] not in {"cervus elaphus", "ursus americanus", "alces alces"}:
            continue
        device = re.split(r"[_ -]img\d+", row["id"], flags=re.IGNORECASE)[0]
        # Keep one sample per camera deployment and retain its original reference.
        current = selected[row["name"]].get(device)
        if current is None or key([42, row["id"]]) < key([42, current["id"]]):
            selected[row["name"]][device] = row
    return {label: sorted(items.values(), key=lambda row: key([42, row["id"]]))
            for label, items in selected.items()}


def _audio_candidates(label: str) -> list[dict[str, str]]:
    response = _request(COMMONS, params={
        "action": "query", "generator": "categorymembers", "gcmtitle": "Category:Audio files of " + label,
        "gcmtype": "file", "gcmlimit": "100", "prop": "imageinfo", "iiprop": "url|extmetadata|size", "format": "json",
    })
    result = []
    source_recordings = set()
    pages = response.json().get("query", {}).get("pages", {})
    for page in sorted(pages.values(), key=lambda item: (item["imageinfo"][0]["size"], item["title"])):
        info = page["imageinfo"][0]
        meta = info["extmetadata"]
        license_url = meta.get("LicenseUrl", {}).get("value", "")
        license_name = meta.get("LicenseShortName", {}).get("value", "")
        if license_name not in {"Public domain", "CC0", "CC BY 3.0", "CC BY-SA 3.0", "CC BY 4.0", "CC BY-SA 4.0"}:
            continue
        if info["size"] > 3_000_000:
            continue
        title = page["title"]
        source = re.search(r"XC\s*(\d+)", title, re.I)
        identity = source.group(1) if source else title.rsplit(".", 1)[0].casefold()
        if identity in source_recordings:
            continue
        source_recordings.add(identity)
        result.append({"id": str(page["pageid"]), "url": info["url"], "reference": info["descriptionurl"],
                       "title": title, "license": license_name, "license_url": license_url,
                       "creator_html": meta.get("Artist", {}).get("value", "")})
    return result


def _acquire(item: dict[str, str], target: Path, modality: str) -> dict[str, str]:
    prior = item.get("sha256")
    if not target.is_file() or (prior and prior != digest(target)):
        raw = _request(item["url"]).content
        if modality == "image":
            with Image.open(io.BytesIO(raw)) as source_image:
                image = ImageOps.exif_transpose(source_image).convert("RGB")
                image.thumbnail((768, 768))
                atomic_write(target, lambda path: image.save(path, format="JPEG", quality=87))
        else:
            def transcode(path: Path) -> None:
                subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", "pipe:0",
                                "-t", "10", "-ac", "1", "-ar", "16000", "-f", "wav", str(path)],
                               input=raw, check=True, capture_output=True)

            atomic_write(target, transcode)
    return {**item, "local_path": target.relative_to(ROOT).as_posix(), "sha256": digest(target)}


def prepare(archive: Path, audio_labels: list[str], inventory_only: bool = False) -> None:
    """Build the reproducible sample inventory and its attribution records."""
    output = DEMO / "media"
    output.mkdir(parents=True, exist_ok=True)
    choices = _camera_candidates(archive)
    tasks = []
    claimed_devices = set()
    for label, records in choices.items():
        mode = "unlabeled" if label == "alces alces" else "train"
        slots = (["unlabeled"] * 5 + ["test"] * 3) if mode == "unlabeled" else [*SLOTS, "paired"]
        candidates = []
        for row in records:
            device = re.split(r"[_ -]img\d+", row["id"], flags=re.IGNORECASE)[0]
            if device in claimed_devices:
                continue
            candidates.append(row)
            claimed_devices.add(device)
            if len(candidates) == len(slots):
                break
        if len(candidates) != len(slots):
            raise ValueError(f"Insufficient independent camera deployments for {label}.")
        for row, split in zip(candidates, slots):
            info = {"id": row["id"], "url": NACTI + quote(row["filename"]), "reference": NACTI_INFO,
                    "title": row["filename"], "site_id": row["location"],
                    "license": "CDLA-Permissive-1.0",
                    "license_url": "https://cdla.dev/permissive-1-0/"}
            tasks.append(("image", label, split, info))
    for i, label in enumerate(audio_labels):
        slots = (["unlabeled"] * 5 + ["test"] * 3) if i == 2 else [*SLOTS, "paired"]
        records = _audio_candidates(label)
        if len(records) < len(slots):
            raise ValueError(f"Commons has only {len(records)} eligible recordings for {label}.")
        tasks.extend(("audio", label.casefold(), split, item) for split, item in zip(slots, records))

    def collect(task: tuple[str, str, str, dict[str, str]]) -> tuple[dict[str, Any], dict[str, str]]:
        modality, label, split, info = task
        record_id = f"{modality}-{key(info['id'])[:14]}"
        suffix = ".wav" if modality == "audio" else ".jpg"
        target = output / (record_id + suffix)
        provenance = {**info, "local_path": target.relative_to(ROOT).as_posix()}
        if inventory_only:
            if target.is_file():
                provenance["sha256"] = digest(target)
        else:
            try:
                provenance = _acquire(info, target, modality)
                LOG.info("Prepared %s %s %s", modality, split, record_id)
            except (requests.RequestException, OSError, subprocess.SubprocessError) as exc:
                LOG.error("Media download failed for %s (%s).", record_id, exc)
        return ({
            "id": record_id, "event_id": record_id, "modality": modality,
            "path": provenance["local_path"], "label": "" if split == "unlabeled" else label,
            "split": split, "site_id": info.get("site_id", ""), "synthetic_pairing": False,
            "source_dataset": "nacti" if modality == "image" else "wikimedia-commons",
            "quality_flags": "",
        }, provenance)

    with ThreadPoolExecutor(max_workers=5) as executor:
        result = list(executor.map(collect, (task for task in tasks if task[0] == "image")))
    result.extend(collect(task) for task in tasks if task[0] == "audio")
    rows = [row for row, _ in result]
    for index, pair in enumerate(zip(*[[row for row in rows if row["split"] == "paired" and row["modality"] == name]
                                       for name in ("audio", "image")])):
        for row in pair:
            row.update(event_id=f"synthetic-pair-{index}", split="test", synthetic_pairing=True)
    generator = np.random.default_rng(42)
    for index in range(4):
        event_id = f"synthetic-background-{index}"
        path = output / (event_id + ".wav")
        wave = (generator.normal(0, 0.004, 16_000 * 4) * 32767).astype(np.int16)
        write(path, 16_000, wave)
        rows.append({"id": event_id, "event_id": event_id, "modality": "audio",
                     "path": path.relative_to(ROOT).as_posix(), "label": "__noise__",
                     "split": "test" if index >= 2 else "train", "site_id": "",
                     "source_dataset": "procedural-background", "synthetic_pairing": False,
                     "quality_flags": "synthetic_audio_mix"})
    with (DEMO / "inventory.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(DEMO / "attribution.json", [item for _, item in result])
    LOG.info("Prepared %s sample records in %s", len(rows), DEMO)
    missing = [item["local_path"] for _, item in result if "sha256" not in item]
    if missing and not inventory_only:
        raise RuntimeError(f"{len(missing)} media files are missing. Run this command again to resume.")


def resume() -> None:
    """Download missing media using the saved source references."""
    attribution = DEMO / "attribution.json"
    entries = read_json(attribution)

    def redownload(entry: dict[str, str]) -> dict[str, str]:
        target = ROOT / entry["local_path"]
        modality = "audio" if target.suffix == ".wav" else "image"
        try:
            result = _acquire(entry, target, modality)
            LOG.info("Prepared %s", target.name)
            return result
        except (requests.RequestException, OSError, subprocess.SubprocessError) as exc:
            LOG.error("Media download failed for %s (%s).", target.name, exc)
            return entry

    with ThreadPoolExecutor(max_workers=5) as executor:
        images = list(executor.map(redownload, (item for item in entries if item["local_path"].endswith(".jpg"))))
    entries = images + [redownload(item) for item in entries if item["local_path"].endswith(".wav")]
    write_json(attribution, entries)
    missing = [item["local_path"] for item in entries if "sha256" not in item]
    if missing:
        raise RuntimeError(f"{len(missing)} media files are missing. Run --resume to retry.")


def main() -> None:
    """Acquire the demo recordings and camera-trap images."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nacti_archive", type=Path, nargs="?")
    parser.add_argument("--audio-species", nargs=3, default=["Turdus merula", "Parus major", "Strix aluco"])
    parser.add_argument("--inventory-only", action="store_true",
                        help="Write source references and record hashes for already downloaded media.")
    parser.add_argument("--resume", action="store_true", help="Use the saved demo inventory and media links.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.resume:
        resume()
    elif args.nacti_archive:
        prepare(args.nacti_archive, args.audio_species, args.inventory_only)
    else:
        parser.error("provide the NACTI CSV archive or --resume")


if __name__ == "__main__":
    main()
