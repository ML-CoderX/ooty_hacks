"""Share one frozen OpenCLIP encoder between image and text features."""

from functools import lru_cache
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from .adaption_knowledge import trusted_export_facts
from .config import ROOT, ProjectConfig, get_config
from .logging_utils import configure_logging, get_logger
from .schema import atomic_write

LOG = get_logger(__name__)
ARCH, WEIGHTS = "ViT-B-32", "openai"


def unit(vector: np.ndarray) -> np.ndarray:
    """Normalize a finite nonzero embedding."""
    value = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(value)
    if value.ndim != 1 or not np.isfinite(value).all() or norm == 0:
        raise ValueError("Expected a finite nonzero one-dimensional embedding")
    return value / norm


@lru_cache(maxsize=1)
def _encoder(model_name: str) -> tuple[Any, Any, Any]:
    if model_name != "openclip-vit-b-32":
        raise ValueError(f"Unsupported shared image/text encoder {model_name!r}")
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(ARCH, pretrained=WEIGHTS, device="cpu")
    return model.eval(), preprocess, open_clip.get_tokenizer(ARCH)


def _file(config: ProjectConfig, record_id: str) -> Path:
    if not record_id or record_id in {".", ".."} or any(char in record_id for char in "/\\:"):
        raise ValueError("Invalid record ID for image cache")
    return config.paths.embeddings / config.models.vision / f"{record_id}.npy"


def _read(path: Path) -> np.ndarray:
    vector = np.load(path, allow_pickle=False)
    if vector.shape == (1, 512):
        vector = vector[0]
    if vector.shape != (512,):
        raise ValueError(f"Unexpected ViT-B/32 vector shape at {path}")
    return unit(vector)


def load_image_vector(record_id: str, config: ProjectConfig) -> np.ndarray | None:
    """Read an existing cached global ViT-B/32 image vector."""
    path = _file(config, record_id)
    return _read(path) if path.is_file() else None


def embed_images(manifest: pd.DataFrame, config: ProjectConfig) -> None:
    """Cache real images with the same frozen OpenCLIP weights used for text."""
    for row in manifest.to_dict("records"):
        if row["modality"] != "image" or str(row["source_dataset"]).startswith(("fixture:", "stub_")):
            continue
        if {"missing_file", "corrupt_media"}.intersection(row["quality_flags"]):
            continue
        output = _file(config, row["id"])
        if output.is_file():
            _read(output)
            continue
        try:
            with Image.open(ROOT / row["path"]) as image:
                pixels = ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, ValueError) as exc:
            LOG.warning("Skipping image %s (%s)", row["id"], type(exc).__name__)
            continue
        import torch

        model, preprocess, _ = _encoder(config.models.vision)
        with torch.inference_mode():
            embedding = model.encode_image(preprocess(pixels).unsqueeze(0)).cpu().numpy()[0]
        vector = unit(embedding).astype(np.float32)
        atomic_write(output, lambda temporary: np.save(temporary, vector, allow_pickle=False))


def adaption_text_vectors(config: ProjectConfig, classes: set[str]) -> dict[str, np.ndarray]:
    """Encode one source-backed visual description per train class."""
    if not config.adaption.enabled or config.adaption.blend_weight == 0:
        return {}
    descriptions = {
        fact["species"]: fact["value"] for fact in trusted_export_facts(config)
        if fact.get("field") == "visual_description" and fact.get("species") in classes
        and fact.get("verified") is False and isinstance(fact.get("value"), str) and fact["value"].strip()
    }
    result: dict[str, np.ndarray] = {}
    for label, description in sorted(descriptions.items()):
        digest = hashlib.sha256(f"{ARCH}|{WEIGHTS}|{description}".encode()).hexdigest()
        target = config.paths.embeddings / f"{config.models.vision}-text" / f"{digest}.npy"
        if target.is_file():
            result[label] = _read(target)
            continue
        import torch

        model, _, tokenize = _encoder(config.models.vision)
        with torch.inference_mode():
            embedding = model.encode_text(tokenize([description])).cpu().numpy()[0]
        result[label] = unit(embedding)
        atomic_write(target, lambda temporary: np.save(temporary, result[label], allow_pickle=False))
    return result


def main() -> None:
    """Populate real image embeddings independently of the audio pipeline."""
    configure_logging()
    config = get_config()
    table = pq.read_table(config.paths.manifest)
    metadata = table.schema.metadata or {}
    if any(metadata.get(flag) == b"true" for flag in (b"fixture", b"stub")):
        raise SystemExit("Image embedding requires a real-data manifest.")
    embed_images(table.to_pandas(), config)


if __name__ == "__main__":
    main()
