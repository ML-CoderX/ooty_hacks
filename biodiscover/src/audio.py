"""Manifest-driven audio features, quality records and pretrained window caching."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from filelock import FileLock

from .audio_model import AST, PANNS, AudioEncoder, load_encoder
from .audio_signal import SAMPLE_RATE, audio_quality, concurrent_onsets, iter_windows, load_audio
from .config import ROOT, ProjectConfig, get_config
from .logging_utils import configure_logging, get_logger
from .schema import ManifestRow, atomic_write, save_json, validate_manifest

LOG = get_logger(__name__)
CACHE_VERSION = 2
QUALITY_METRICS = ("snr_db", "spectral_flatness", "clipping_ratio", "silence_ratio", "low_frequency_ratio")
QUALITY_COLUMNS = [
    "id", "event_id", "scope", "window_index", "start_s", "end_s", "padded",
    *QUALITY_METRICS, "overlap_candidate", "quality_flags", "encoder", "embedding_path", "audioset_path", "fingerprint",
]


@dataclass
class Prepared:
    """Quality measurements and model windows from one decoded recording."""

    recording: dict[str, Any]
    windows: list[dict[str, Any]]
    samples: list[np.ndarray]


def manifest_audio(config: ProjectConfig, subset: pd.DataFrame | None = None) -> list[ManifestRow]:
    """Read audio exclusively from the configured Parquet manifest, filtering by record ID."""
    rows = validate_manifest(pd.read_parquet(config.paths.manifest))
    chosen = None if subset is None else set(subset["id"])
    if chosen is not None and not chosen <= {row.id for row in rows}:
        raise ValueError("Audio subset contains IDs absent from the manifest")
    audio = [row for row in rows if row.modality == "audio" and (chosen is None or row.id in chosen)]
    ids = {row.id.casefold() for row in rows if row.modality == "audio"}
    if len(ids) != sum(row.modality == "audio" for row in rows):
        raise ValueError("Audio record IDs collide on a case-insensitive filesystem")
    for name in ids:
        base, _, suffix = name.rpartition("_")
        if (name in {".", ".."} or any(c in name for c in '/\\:<>|?*"') or
                (suffix.isdecimal() and base in ids)):
            raise ValueError(f"Unsafe or colliding audio cache identifier: {name!r}")
    return audio


def quality_path(config: ProjectConfig) -> Path:
    """Return the shared audio quality artifact path."""
    return config.paths.cache / "quality" / "audio.parquet"


def cached_windows(config: ProjectConfig, rows: list[ManifestRow]) -> pd.DataFrame:
    """Read window features whose media and preprocessing still match the manifest."""
    path = quality_path(config)
    if not path.is_file():
        return pd.DataFrame(columns=QUALITY_COLUMNS)
    quality = pd.read_parquet(path)
    if "fingerprint" not in quality:
        return pd.DataFrame(columns=QUALITY_COLUMNS)
    keys = {row.id: key for row in rows if (key := _fingerprint(row, config)) is not None}
    unchanged = quality["fingerprint"].notna() & quality["fingerprint"].eq(quality["id"].map(keys))
    existing = quality["embedding_path"].map(lambda path: isinstance(path, str) and Path(path).is_file())
    return quality.loc[(quality["scope"] == "window") & unchanged & existing].copy()


def _flags(quality: dict[str, float], config: ProjectConfig) -> list[str]:
    return ["low_quality"] if quality["snr_db"] < config.audio.snr_floor_db else []


def _prepare(row: ManifestRow, config: ProjectConfig, *, keep_samples: bool = True) -> Prepared:
    path = ROOT / row.path
    base = {"id": row.id, "event_id": row.event_id, "scope": "recording", "window_index": -1}
    try:
        wave, native = load_audio(path)
    except (OSError, ValueError, RuntimeError) as exc:
        flags = {*row.quality_flags, "corrupt_media"}
        if isinstance(exc, FileNotFoundError):
            flags.add("missing_file")
        if str(exc) == "zero_length":
            flags.add("zero_length")
        LOG.warning("Skipped audio %s (%s)", row.id, exc)
        return Prepared({**base, "quality_flags": sorted(flags)}, [], [])
    settings = config.audio
    quality = audio_quality(wave, settings, native)
    recording = {**base, **quality, "start_s": 0.0, "end_s": len(wave) / SAMPLE_RATE,
                 "quality_flags": sorted(set(row.quality_flags + _flags(quality, config)))}
    windows, samples = [], []
    scale = len(native) / len(wave)
    for index, (start, end, padded) in enumerate(iter_windows(wave, settings)):
        actual = wave[start:end]
        native_part = native[round(start * scale):round(end * scale)]
        metrics = audio_quality(actual, settings, native_part if len(native_part) else None)
        windows.append({
            **base, **metrics, "scope": "window", "window_index": index,
            "start_s": start / SAMPLE_RATE, "end_s": end / SAMPLE_RATE, "padded": len(actual) < len(padded),
            "quality_flags": sorted(set(row.quality_flags + _flags(metrics, config))),
            "overlap_candidate": concurrent_onsets(actual, settings),
        })
        if keep_samples:
            samples.append(padded)
    return Prepared(recording, windows, samples)


def _cache(config: ProjectConfig) -> Path:
    return config.paths.embeddings / "audio"


def _fingerprint(row: ManifestRow, config: ProjectConfig) -> str | None:
    try:
        stat = (ROOT / row.path).stat()
    except OSError:
        return None
    key = [CACHE_VERSION, row.path, stat.st_size, stat.st_mtime_ns, row.event_id, row.quality_flags,
           config.models.audio, config.audio.model_dump(mode="json", exclude={"batch_size"})]
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def _receipt(root: Path, record_id: str, fingerprint: str | None) -> dict | None:
    path = root / "records" / f"{record_id}.json"
    if fingerprint is None or not path.is_file():
        return None
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
        needed = [root / f"{record_id}.npy", root / "audioset" / f"{record_id}.npy"]
        needed.extend(root / f"{record_id}_{row['window_index']}.npy" for row in receipt["windows"])
        if receipt["fingerprint"] == fingerprint and all(p.is_file() for p in needed):
            vector = np.load(needed[0], allow_pickle=False)
            expected = {PANNS: 4096, AST: 1536}[receipt["encoder"]]
            if vector.shape == (expected,) and np.isfinite(vector).all():
                receipt["vector"] = vector
                return receipt
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _npy(path: Path, value: np.ndarray) -> None:
    atomic_write(path, lambda temporary: np.save(temporary, value, allow_pickle=False))


def encode_windows(
    encoder: AudioEncoder, samples: list[np.ndarray], batch_size: int, model: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch fixed-size windows and reject malformed neural outputs."""
    dimension = {PANNS: 2048, AST: 768}[model]
    features, probabilities = [], []
    for start in range(0, len(samples), batch_size):
        batch = np.stack(samples[start:start + batch_size])
        vectors, scores = encoder.encode(batch)
        if (vectors.shape != (len(batch), dimension) or scores.shape != (len(batch), 527)
                or not np.isfinite(vectors).all() or not np.isfinite(scores).all()
                or np.any((scores < 0) | (scores > 1))):
            raise ValueError(f"{model} returned invalid audio features or AudioSet probabilities")
        features.append(vectors.astype(np.float32, copy=False))
        probabilities.append(scores.astype(np.float32, copy=False))
    return np.concatenate(features), np.concatenate(probabilities)


def _write_record(root: Path, ready: Prepared, fingerprint: str | None, model: str,
                  features: np.ndarray, probabilities: np.ndarray) -> dict:
    record_id = ready.recording["id"]
    aggregate = np.concatenate((features.mean(axis=0), features.max(axis=0)))
    _npy(root / f"{record_id}.npy", aggregate)
    tag_path = root / "audioset" / f"{record_id}.npy"
    _npy(tag_path, probabilities)
    for window, vector in zip(ready.windows, features):
        target = root / f"{record_id}_{window['window_index']}.npy"
        _npy(target, vector)
        window.update(encoder=model, embedding_path=str(target), audioset_path=str(tag_path), fingerprint=fingerprint)
    ready.recording.update(encoder=model, embedding_path=str(root / f"{record_id}.npy"), fingerprint=fingerprint)
    receipt = {"fingerprint": fingerprint, "encoder": model, "recording": ready.recording, "windows": ready.windows}
    save_json(root / "records" / f"{record_id}.json", receipt)
    return {**receipt, "vector": aggregate}


def _save_quality(config: ProjectConfig, records: list[dict], windows: list[dict]) -> pd.DataFrame:
    path = quality_path(config)
    updated = pd.DataFrame.from_records([*records, *windows], columns=QUALITY_COLUMNS)
    # Preserve other records when a caller intentionally embeds only part of the manifest.
    if path.is_file():
        previous = pd.read_parquet(path)
        active = {row.id for row in manifest_audio(config)}
        retained = previous[previous["id"].isin(active) & ~previous["id"].isin(updated["id"])]
        if not retained.empty:
            updated = pd.concat([retained, updated], ignore_index=True)
    atomic_write(path, lambda temporary: updated.to_parquet(temporary, index=False))
    return pd.DataFrame.from_records(windows, columns=QUALITY_COLUMNS)


def _select_encoder(config: ProjectConfig, chosen: str) -> tuple[str, AudioEncoder]:
    try:
        return chosen, load_encoder(config, chosen)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        if chosen != PANNS or not config.audio.fallback_to_ast:
            raise
        LOG.warning("Cnn14 unavailable (%s). Trying the AST fallback.", exc)
        return AST, load_encoder(config, AST)


def embed_audio(
    manifest_subset: pd.DataFrame | None = None, config: ProjectConfig | None = None,
) -> tuple[list[str], pd.DataFrame, np.ndarray]:
    """Return usable IDs, window metadata and concatenated mean/max vectors."""
    config = config or get_config()
    root = _cache(config)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".audio.lock"), timeout=60):
        return _embed(manifest_audio(config, manifest_subset), config, root)


def _embed(rows: list[ManifestRow], config: ProjectConfig, root: Path, *,
           forced_model: str | None = None, encoder: AudioEncoder | None = None) -> tuple[list[str], pd.DataFrame, np.ndarray]:
    started = perf_counter()
    requested = config.models.audio
    keys = {row.id: _fingerprint(row, config) for row in rows}
    receipts = {row.id: hit for row in rows if (hit := _receipt(root, row.id, keys[row.id]))}
    supported = {requested}
    if requested == PANNS and config.audio.fallback_to_ast:
        supported.add(AST)
    available = {hit["encoder"] for hit in receipts.values()} & supported
    model = forced_model or (requested if requested in available or not available else AST)
    results = {name: hit for name, hit in receipts.items() if hit["encoder"] == model}
    hits = len(results)
    invalid = []
    waiting: list[tuple[str, Prepared]] = []
    def flush() -> None:
        if not waiting:
            return
        batch = [sample for _, prepared in waiting for sample in prepared.samples]
        vectors, probabilities = encode_windows(encoder, batch, config.audio.batch_size, model)
        offset = 0
        for name, ready in waiting:
            end = offset + len(ready.samples)
            if end > offset:
                results[name] = _write_record(root, ready, keys[name], model, vectors[offset:end], probabilities[offset:end])
            offset = end
        waiting.clear()

    pending_windows = 0
    for row in rows:
        if row.id in results:
            continue
        ready = _prepare(row, config)
        if not ready.windows:
            invalid.append(ready.recording)
            continue
        if encoder is None:
            chosen, encoder = _select_encoder(config, model)
            if chosen != model and results:
                return _embed(rows, config, root, forced_model=chosen, encoder=encoder)
            model = chosen
        waiting.append((row.id, ready))
        pending_windows += len(ready.windows)
        if pending_windows >= config.audio.batch_size:
            flush()
            pending_windows = 0
    flush()
    ids = [row.id for row in rows if row.id in results]
    records = invalid + [results[name]["recording"] for name in ids]
    windows = [window for name in ids for window in results[name]["windows"]]
    table = _save_quality(config, records, windows)
    rate = hits / len(ids) if ids else 0.0
    LOG.info("Audio cache hits %s/%s usable recordings (%.1f%%), %s skipped, %.2f s, encoder %s",
             hits, len(ids), 100 * rate, len(invalid), perf_counter() - started, model)
    return ids, table, np.stack([results[name]["vector"] for name in ids]) if ids else np.empty((0, 0))


def measure_manifest_quality(config: ProjectConfig) -> pd.DataFrame:
    """Compute quality and onset evidence even when pretrained weights are unavailable."""
    root = _cache(config)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".audio.lock"), timeout=60):
        rows = manifest_audio(config)
        prepared = []
        for row in rows:
            hit = _receipt(root, row.id, _fingerprint(row, config))
            prepared.append(Prepared(hit["recording"], hit["windows"], []) if hit else _prepare(row, config, keep_samples=False))
        windows = _save_quality(config, [item.recording for item in prepared],
                                [window for item in prepared for window in item.windows])
    LOG.info("Measured quality for %s manifest recordings and %s windows", len(rows), len(windows))
    return windows


def main() -> None:
    """Run embedding or offline signal diagnostics on the configured manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality-only", action="store_true")
    parser.add_argument("--model", choices=[PANNS, AST])
    args = parser.parse_args()
    configure_logging()
    config = get_config()
    if args.model:
        config = config.model_copy(update={"models": config.models.model_copy(update={"audio": args.model})})
    try:
        if args.quality_only:
            measure_manifest_quality(config)
        else:
            embed_audio(config=config)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        LOG.error("Audio stage failed: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
