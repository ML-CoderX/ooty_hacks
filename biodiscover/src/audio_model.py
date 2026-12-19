"""Pretrained audio embedding backends with a common batch interface."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from time import monotonic
from typing import Protocol

import numpy as np

from .audio_signal import SAMPLE_RATE, resample
from .config import ROOT, ProjectConfig
from .schema import atomic_write

PANNS = "panns-cnn14"
AST = "ast-audioset"
AST_REPO = "MIT/ast-finetuned-audioset-10-10-0.4593"
AST_REVISION = "f826b80d28226b62986cc218e5cec390b1096902"
PANNS_FILENAME = "Cnn14_mAP=0.431.pth"
PANNS_URL = "https://zenodo.org/records/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
LABELS_URL = "https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv"


class AudioEncoder(Protocol):
    """Return window features and AudioSet probabilities in index order."""

    def encode(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Encode a batch of mono, 32 kHz windows."""
        ...


def _fetch(path: Path, url: str, expected_bytes: int | None = None) -> None:
    if path.is_file() and path.stat().st_size > 0 and (expected_bytes is None or path.stat().st_size == expected_bytes):
        return
    import requests

    def transfer(temporary: Path) -> None:
        deadline = monotonic() + 180
        with requests.get(url, stream=True, timeout=(10, 20)) as reply, temporary.open("wb") as sink:
            reply.raise_for_status()
            for chunk in reply.iter_content(1 << 20):
                if monotonic() > deadline:
                    raise TimeoutError(f"Timed out downloading {path.name}")
                sink.write(chunk)
        if expected_bytes is not None and temporary.stat().st_size != expected_bytes:
            raise OSError(f"Incomplete checkpoint {path.name}")

    atomic_write(path, transfer)


class _Panns:
    def __init__(self, config: ProjectConfig, device: str) -> None:
        if importlib.util.find_spec("panns_inference") is None:
            raise ImportError("panns_inference is unavailable")
        checkpoint = config.audio.panns_checkpoint
        if checkpoint is None:
            checkpoint = config.paths.cache / "models" / PANNS_FILENAME
            _fetch(checkpoint, PANNS_URL, 327428481)
        else:
            checkpoint = ROOT / checkpoint
            if not checkpoint.is_file() or checkpoint.stat().st_size < 300_000_000:
                raise FileNotFoundError(f"Missing or incomplete Cnn14 checkpoint {checkpoint}")
        # The published package otherwise invokes wget at import time on Windows.
        _fetch(Path.home() / "panns_data" / "class_labels_indices.csv", LABELS_URL)
        from panns_inference import AudioTagging

        self.model = AudioTagging(checkpoint_path=str(checkpoint), device=device)

    def encode(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        probabilities, features = self.model.inference(batch)
        return features, probabilities


class _Ast:
    def __init__(self, config: ProjectConfig, device: str) -> None:
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        checkpoint = config.audio.ast_checkpoint
        local = ROOT / checkpoint
        name = str(local) if local.is_dir() else checkpoint
        options = {"revision": AST_REVISION} if name == AST_REPO else {}
        self.extractor = ASTFeatureExtractor.from_pretrained(name, **options)
        self.model = ASTForAudioClassification.from_pretrained(name, use_safetensors=True, **options).eval().to(device)
        self.device = device

    def encode(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import torch

        waves = [resample(row, SAMPLE_RATE, 16000) for row in batch]
        inputs = self.extractor(waves, sampling_rate=16000, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model.audio_spectrogram_transformer(**inputs)
            features = output.last_hidden_state[:, 2:].mean(dim=1)
            probabilities = self.model.classifier(output.pooler_output).sigmoid()
        return features.cpu().numpy(), probabilities.cpu().numpy()


def load_encoder(config: ProjectConfig, name: str) -> AudioEncoder:
    """Instantiate the selected frozen backend on CUDA when available."""
    if name not in {PANNS, AST}:
        raise ValueError(f"Unsupported audio encoder {name!r}. Use {PANNS!r} or {AST!r}.")
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return _Panns(config, device) if name == PANNS else _Ast(config, device)
