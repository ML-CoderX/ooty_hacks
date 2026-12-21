"""Rebuild the real reviewer artifacts from the attributed, bounded sample."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from zipfile import ZipFile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from huggingface_hub import hf_hub_download
import pandas as pd
import requests

from src import audio, evaluate, pipeline, vision
from src.audio_model import AST_REPO, AST_REVISION
from src.config import ROOT, ProjectConfig, get_config
from src.logging_utils import configure_logging, get_logger
from src.schema import atomic_write, save_json, validate_manifest

LOG = get_logger(__name__)
SAMPLE = ROOT / "data" / "review_sample.zip"
CLIP_REPO = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
AST_SHA256 = "ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d"
CLIP_SHA256 = "ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6"


def _digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def _download_ranges(url: str, path: Path, size: int) -> None:
    """Resume and validate bounded ranges of a published checkpoint."""
    parts = path.with_suffix(".parts")
    parts.mkdir(parents=True, exist_ok=True)
    chunk = 4 << 20

    def part(start: int) -> Path:
        end = min(start + chunk, size) - 1
        target = parts / str(start)
        if target.is_file() and target.stat().st_size == end - start + 1:
            return target
        for attempt in range(3):
            try:
                response = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=(15, 45), stream=True)
                with response:
                    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise OSError(f"Unexpected checkpoint range at offset {start}")
                    content = response.content
                if len(content) != end - start + 1:
                    raise OSError(f"Incomplete checkpoint range at offset {start}")
                write = partial(Path.write_bytes, data=content)
                atomic_write(target, write)
                return target
            except OSError:
                if attempt == 2:
                    raise
        raise RuntimeError("Range retry exited without a result")

    with ThreadPoolExecutor(max_workers=12) as pool, path.open("wb") as stream:
        for index, target in enumerate(pool.map(part, range(0, size, chunk)), 1):
            stream.write(target.read_bytes())
            if index % 16 == 0:
                LOG.info("%s: %s MiB verified for length", path.name, index * chunk // (1 << 20))


def _checkpoint(path: Path, repository: str, filename: str, digest: str, size: int, revision: str = "main") -> None:
    if _digest(path) == digest:
        return
    LOG.info("Downloading %s from %s", filename, repository)

    partial = path.with_suffix(".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        _download_ranges(f"https://huggingface.co/{repository}/resolve/{revision}/{filename}", partial, size)
    except OSError as error:
        LOG.warning("Direct download failed (%s). Retrying through the Hugging Face cache.", type(error).__name__)
        shutil.copyfile(hf_hub_download(repository, filename, revision=revision), partial)
    parts = partial.with_suffix(".parts")
    valid = _digest(partial) == digest
    for start in range(0, size, 4 << 20):
        (parts / str(start)).unlink(missing_ok=True)
    if parts.is_dir():
        parts.rmdir()
    if not valid:
        partial.unlink(missing_ok=True)
        raise ValueError(f"Published checksum does not match {repository}/{filename}")
    partial.replace(path)


def review_config() -> ProjectConfig:
    """Use attributed sample data and the verified local checkpoints."""
    base = get_config()
    data = ROOT / "data" / "reviewer"
    models = base.paths.cache / "models"
    return base.model_copy(update={
        "paths": base.paths.model_copy(update={"data": data, "manifest_file": ROOT / "data" / "manifest.parquet"}),
        "models": base.models.model_copy(update={"audio": "ast-audioset", "vision": "openclip-vit-b-32"}),
        "audio": base.audio.model_copy(update={"ast_checkpoint": str(models / "ast-audioset"), "batch_size": 2}),
        "vision": base.vision.model_copy(update={"checkpoint": models / "open_clip_model.safetensors"}),
        "holdout_species": ["alces alces", "odocoileus hemionus"],
        "adaption": base.adaption.model_copy(update={"enabled": False}),
    })


def _unpack_sample(config: ProjectConfig) -> None:
    with ZipFile(SAMPLE) as bundle:
        for member in bundle.infolist():
            if member.is_dir():
                continue
            path = Path(member.filename)
            if path.parts[0] == "features":
                continue
            if path.parts[0] not in {"raw", "ast-config"} or path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unexpected sample archive member {member.filename}")
            target = (config.paths.cache / "models" / "ast-audioset" / path.name
                      if path.parts[0] == "ast-config" else config.paths.data / path)
            content = bundle.read(member)
            if not target.is_file() or target.read_bytes() != content:
                atomic_write(target, partial(Path.write_bytes, data=content))
    for name in ("habitat_table.csv", "label_synonyms.csv"):
        source = ROOT / "data" / name
        atomic_write(config.paths.data / name, partial(shutil.copyfile, source))


def _restore_features(config: ProjectConfig) -> None:
    """Reuse checksum-matched frozen features and regenerate local cache receipts."""
    rows = validate_manifest(pd.read_parquet(config.paths.manifest))
    with ZipFile(SAMPLE) as bundle:
        index = json.loads(bundle.read("features/index.json"))
        if index["checkpoint_sha256"] != {"audio": AST_SHA256, "image": CLIP_SHA256}:
            raise ValueError("Review feature cache was generated with different checkpoints")
        for row in rows:
            entry = index["records"].get(row.id)
            if not entry or _digest(ROOT / row.path) != entry["media_sha256"]:
                continue
            folder = config.paths.embeddings / row.modality
            if row.modality == "audio":
                if index["audio_settings"] != config.audio.model_dump(mode="json", exclude={"ast_checkpoint", "batch_size"}):
                    continue
                fingerprint = audio._fingerprint(row, config)
                if audio._receipt(folder, row.id, fingerprint) is not None:
                    continue
                receipt_path = folder / "records" / f"{row.id}.json"
                receipt = json.loads(bundle.read(f"features/audio/records/{row.id}.json"))
                receipt["fingerprint"] = fingerprint
                for item in [receipt["recording"], *receipt["windows"]]:
                    for field in ("embedding_path", "audioset_path"):
                        if item.get(field):
                            item[field] = str(folder / item[field])
                    item["fingerprint"] = fingerprint
            else:
                encoder = vision.image_encoder_id(config)
                if vision.load_image_vector(row.id, config) is not None:
                    continue
                receipt_path = folder / "_meta" / f"{row.id}.json"
                source = (ROOT / row.path).resolve()
                stat = source.stat()
                receipt = json.loads(bundle.read(f"features/image/_meta/{row.id}.json"))
                receipt.update(path=str(source), source_stat=[stat.st_size, stat.st_mtime_ns], encoder=encoder)
            for name in entry["vectors"]:
                relative = Path(name)
                if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".npy":
                    raise ValueError(f"Unexpected review embedding path {name}")
                content = bundle.read(f"features/{row.modality}/{name}")
                atomic_write(folder / relative, partial(Path.write_bytes, data=content))
            save_json(receipt_path, receipt)


def main() -> None:
    """Prepare the sample, regenerate features as needed, and publish reviewer outputs."""
    configure_logging()
    config = review_config()
    os.environ.setdefault("MPLCONFIGDIR", str(config.paths.cache / "matplotlib"))
    from scripts.export_dashboard_figures import export_figures

    _unpack_sample(config)
    _checkpoint(Path(config.audio.ast_checkpoint) / "model.safetensors", AST_REPO,
                "model.safetensors", AST_SHA256, 346_404_948, AST_REVISION)
    _checkpoint(config.vision.checkpoint, CLIP_REPO, "open_clip_model.safetensors", CLIP_SHA256, 605_143_316)
    start = perf_counter()
    for stage in pipeline.STAGES[:-1]:
        if stage == "embed":
            _restore_features(config)
        pipeline.run_pipeline(config, dataset="real", stage=stage)
    report = evaluate.run_grading(config, fast=True)
    if report["system"]["status"] != "measured":
        raise RuntimeError("Reviewer evaluation did not score the real sample")
    export_figures(ROOT, config.paths.figures / "dashboard_static")
    LOG.info("Completed reviewer pipeline in %.2f seconds after data and model setup", perf_counter() - start)


if __name__ == "__main__":
    main()
