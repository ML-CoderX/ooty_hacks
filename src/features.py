"""Cache frozen regional embeddings and quality evidence per media record."""

from __future__ import annotations

import logging
import math
import wave
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage, signal

from src.io import ROOT, atomic_write, digest, key, read_json, write_json
from src.schema import ManifestRow

LOG = logging.getLogger(__name__)
AST_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
# AST AudioSet tags. Insects are treated as background for the demo's bird task.
ANIMAL_TAGS = ("animal", "wild animals", "bird", "bird vocalization, bird call, bird song",
               "chirp, tweet", "squawk", "pigeon, dove", "crow", "owl", "waterfowl",
               "frog", "croak", "dog", "bark", "cat", "meow", "livestock, farm animals, working animals")


class MediaError(ValueError):
    """A decoded media record could not provide usable model input."""


@dataclass
class Features:
    """Embeddings aligned to windows or boxes, plus input quality measurements."""

    vectors: np.ndarray
    regions: list[dict[str, Any]]
    quality: dict[str, float | None]


def unit(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize vectors independently."""
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def quality_weight(modality: str, quality: dict[str, float | None]) -> float:
    """Map per-observation quality proxies to a conservative reliability weight."""
    if modality == "audio":
        snr = quality.get("audio_snr_db")
        return 0.5 if snr is None else float(np.clip((snr + 4) / 22, 0.05, 1))
    blur = quality.get("image_blur")
    occlusion = quality.get("image_occlusion")
    return max(0.05, (1 - (blur if blur is not None else 0.5)) *
               (1 - (occlusion if occlusion is not None else 0.25)))


def audio_snr(wave: np.ndarray) -> float:
    """Estimate SNR from upper and lower quantiles of short-time power in dB."""
    frames = np.array_split(wave, max(1, math.ceil(len(wave) / 320)))
    energies = np.array([np.mean(frame ** 2) for frame in frames])
    low, high = np.quantile(energies, [0.2, 0.9])
    return float(np.clip(10 * np.log10((max(0, high - low) + 1e-10) / (low + 1e-10)), -20, 40))


def image_quality(image: Image.Image, boxes: list[list[float]]) -> dict[str, float]:
    """Estimate blur from Laplacian energy and partial framing from box boundaries."""
    gray = np.asarray(ImageOps.contain(image.convert("L"), (384, 384)), dtype=np.float32)
    sharpness = float(ndimage.laplace(gray).var())
    blur = 1 / (1 + sharpness / 24)
    boundary = [
        sum((x0 < 0.025, y0 < 0.025, x1 > 0.975, y1 > 0.975)) / 4
        for x0, y0, x1, y1 in boxes
    ]
    return {"image_blur": blur, "image_occlusion": float(np.mean(boundary)) if boundary else 0.0}


class FrozenEncoders:
    """Lazy encoder loader. Cache hits never instantiate a deep model."""

    def __init__(self, settings: dict[str, Any]) -> None:
        self.settings = settings

    @cached_property
    def ast(self) -> tuple[Any, Any]:
        """Load the published AudioSet AST backbone and classification layer."""
        import torch
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        torch.manual_seed(self.settings["seed"])
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        kwargs = {"revision": self.settings["ast_revision"]} if "ast_revision" in self.settings else {}
        return (
            ASTFeatureExtractor.from_pretrained(AST_ID, **kwargs),
            ASTForAudioClassification.from_pretrained(AST_ID, **kwargs).eval(),
        )

    @cached_property
    def clip(self) -> tuple[Any, Any]:
        """Load the published OpenAI ViT-B/32 encoder through OpenCLIP."""
        import open_clip
        import torch

        torch.manual_seed(self.settings["seed"])
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        return model.eval(), preprocess

    @cached_property
    def detector(self) -> Any:
        """Load pretrained animal localization weights."""
        from megadetector.detection.run_detector import load_detector

        return load_detector(self.settings.get("detector_checkpoint", "MDV5A"), force_cpu=True)

    def audio(self, path: Path) -> Features:
        """Embed overlapping audio windows and estimate foreground evidence."""
        import soundfile as sf
        import torch

        recording, sr = sf.read(path, dtype="float32", always_2d=True)
        if not len(recording) or not np.isfinite(recording).all():
            raise MediaError("Empty or invalid samples")
        wave = recording.mean(axis=1)
        divisor = math.gcd(sr, 16_000)
        if sr != 16_000:
            wave = signal.resample_poly(wave, 16_000 // divisor, sr // divisor)
        window = round(float(self.settings["audio_window_s"]) * 16_000)
        hop = round(float(self.settings["audio_hop_s"]) * 16_000)
        starts = sorted(set(range(0, max(1, len(wave) - window + 1), hop)) | {max(0, len(wave) - window)})
        chunks = [wave[start:start + window] for start in starts]
        extractor, model = self.ast
        tags = [i for i, title in model.config.id2label.items() if title.casefold() in ANIMAL_TAGS]
        if not tags:
            raise RuntimeError("AST checkpoint has no expected AudioSet animal labels.")
        vectors = []
        regions = []
        with torch.inference_mode():
            for start, chunk in zip(starts, chunks):
                inputs = extractor(chunk, sampling_rate=16_000, return_tensors="pt")
                embedding = model.audio_spectrogram_transformer(**inputs).pooler_output
                animal = model.classifier(embedding).sigmoid()[0, tags].max().item()
                if np.max(np.abs(chunk)) < 1e-4:
                    animal = 0.0
                vectors.append(embedding.numpy()[0])
                regions.append({"start_s": start / 16_000, "end_s": (start + len(chunk)) / 16_000,
                                "biological": animal})
        return Features(unit(np.asarray(vectors)), regions, {"audio_snr_db": audio_snr(wave)})

    def image(self, path: Path) -> Features:
        """Embed animal crops and retain their normalized detector coordinates."""
        import torch

        with Image.open(path) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
        result = self.detector.generate_detections_one_image(
            image, str(path), detection_threshold=float(self.settings["image_detection_min"]),
        )
        if "failure" in result:
            raise MediaError(f"Detector failed: {result['failure']}")
        regions = []
        crops = []
        for detection in result.get("detections", []):
            if str(detection["category"]) != "1":
                continue
            x, y, w, h = detection["bbox"]
            box = np.clip([x, y, x + w, y + h], 0, 1).tolist()
            pixels = [round(value * dimension) for value, dimension in zip(box, image.size * 2)]
            if pixels[0] >= pixels[2] or pixels[1] >= pixels[3]:
                continue
            crops.append(image.crop(pixels))
            regions.append({"xyxy": box, "biological": float(detection["conf"])})
        model, preprocess = self.clip
        # A full-frame embedding is still cached on detector-negative images.
        with torch.inference_mode():
            vectors = model.encode_image(torch.stack([preprocess(crop) for crop in crops or [image]])).numpy()
        return Features(unit(vectors), regions or [{"biological": 0.0}],
                        image_quality(image, [region["xyxy"] for region in regions]))


class Cache:
    """Content-validated cache with independent counters for acceptance checks."""

    def __init__(self, directory: Path, settings: dict[str, Any], offline: bool, root: Path = ROOT) -> None:
        self.directory = directory
        self.settings = settings
        self.offline = offline
        self.root = root
        self.encoders = FrozenEncoders(settings)
        self.hits = 0
        self.computed = 0
        self.errors: dict[str, str] = {}
        self._memo: dict[str, Features | None] = {}

    def get(self, row: ManifestRow) -> Features | None:
        """Return cached or newly extracted features and record media failures."""
        if row["id"] not in self._memo:
            self._memo[row["id"]] = self._load(row)
        return self._memo[row["id"]]

    def _load(self, row: ManifestRow) -> Features | None:
        modality = row["modality"]
        source = self.root / row["path"]
        model = self.settings[f"{modality}_model"]
        target = self.directory / model / f"{row['id']}.npy"
        metadata_path = target.with_suffix(".json")
        try:
            source_hash = digest(source)
        except OSError as exc:
            self.errors[row["id"]] = f"missing_or_unreadable_media: {exc.strerror}"
            LOG.warning("%s: %s", row["id"], self.errors[row["id"]])
            return None
        model_settings = (
            ("audio_window_s", "audio_hop_s", "ast_revision")
            if modality == "audio" else ("image_detection_min", "detector_checkpoint")
        )
        fingerprint = key([model, source_hash, {name: self.settings.get(name) for name in model_settings}])
        if target.is_file() and metadata_path.is_file():
            metadata = read_json(metadata_path)
            if metadata.get("fingerprint") == fingerprint:
                vectors = np.load(target, allow_pickle=False)
                if vectors.ndim != 2 or len(vectors) != len(metadata["regions"]) or not np.isfinite(vectors).all():
                    raise ValueError(f"Invalid embedding cache for {row['id']}: {target}")
                self.hits += 1
                return Features(vectors, metadata["regions"], metadata["quality"])
        try:
            if self.offline:
                self._verify_media(source, modality)
                raise FileNotFoundError(f"Offline cache miss for {row['id']} at {target}. Run python -m src.pipeline without --offline to populate it.")
            encode = self.encoders.audio if modality == "audio" else self.encoders.image
            self._verify_media(source, modality)
        except (OSError, ValueError, RuntimeError) as exc:
            if isinstance(exc, FileNotFoundError):
                raise
            self.errors[row["id"]] = f"corrupt_media: {type(exc).__name__}"
            LOG.warning("%s: %s", row["id"], exc)
            return None
        try:
            features = encode(source)
        except MediaError as exc:
            self.errors[row["id"]] = "unusable_media"
            LOG.warning("%s: %s", row["id"], exc)
            return None
        array = np.asarray(features.vectors, dtype=np.float32)

        def save_vector(path: Path) -> None:
            with path.open("wb") as handle:
                np.save(handle, array, allow_pickle=False)

        atomic_write(target, save_vector)
        write_json(metadata_path, {"fingerprint": fingerprint, "media_sha256": source_hash,
                                   "regions": features.regions, "quality": features.quality})
        self.computed += 1
        return features

    @staticmethod
    def _verify_media(source: Path, modality: str) -> None:
        if modality == "audio":
            if source.suffix.casefold() == ".wav":
                try:
                    with wave.open(str(source), "rb") as recording:
                        if recording.getnframes() == 0:
                            raise ValueError("Empty recording")
                    return
                except (wave.Error, EOFError):
                    # Float WAV and other valid encodings require the full decoder.
                    pass
            import soundfile as sf

            if sf.info(source).frames == 0:
                raise ValueError("Empty recording")
        else:
            with Image.open(source) as handle:
                handle.load()
