"""Normalize metadata and audit exact duplicates, near duplicates and media failures."""

from __future__ import annotations

import hashlib
import math
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from ..config import ROOT
from ..schema import ManifestRow, is_noise_label, validate_manifest
from .common import label_text, manifest_frame, renamed_columns, text_or_none

METADATA_FIELDS = ("site_id", "timestamp", "lat", "lon", "altitude_m", "habitat", "season")


def _file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _hash_chunks(handle)


def _hash_chunks(handle: Any) -> str:
    sha = hashlib.sha256()
    for block in iter(lambda: handle.read(1 << 20), b""):
        sha.update(block)
    return sha.hexdigest()


def _audio_signature(path: Path) -> tuple[float, str]:
    if path.suffix.casefold() == ".wav":
        try:
            with wave.open(str(path), "rb") as audio:
                frames, rate = audio.getnframes(), audio.getframerate()
                frame_bytes = audio.getnchannels() * audio.getsampwidth()
                prefix = audio.readframes(min(rate, frames))
                read = len(prefix) // frame_bytes
                while read < frames:
                    block = audio.readframes(min(65536, frames - read))
                    if not block or len(block) % frame_bytes:
                        break
                    read += len(block) // frame_bytes
                if not frames or read != frames or len(prefix) != min(rate, frames) * frame_bytes:
                    raise ValueError("Empty or truncated WAV")
                return round(frames / rate, 3), hashlib.sha256(prefix).hexdigest()
        except (wave.Error, EOFError):
            with path.open("rb") as handle:
                riff = handle.read(12)
            if len(riff) < 12 or riff[:4] not in (b"RIFF", b"RIFX", b"RF64") or riff[8:] != b"WAVE":
                raise ValueError("Invalid WAV header")
    if path.suffix.casefold() in {".ogg", ".opus"}:
        with path.open("rb") as handle:
            if handle.read(4) != b"OggS":
                raise ValueError("Invalid Ogg header")
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("Install soundfile from requirements.txt to validate this audio format.") from exc
    with sf.SoundFile(path) as audio:
        expected, rate = len(audio), audio.samplerate
        prefix = audio.read(min(rate, expected), dtype="int16", always_2d=True)
        read = len(prefix)
        while len(block := audio.read(65536, dtype="int16", always_2d=True)):
            read += len(block)
        if not expected or read != expected:
            raise ValueError("Empty or truncated audio")
        return round(expected / rate, 3), hashlib.sha256(prefix.astype("<i2", copy=False).tobytes()).hexdigest()


def load_synonyms(path: Path) -> dict[str, str]:
    """Read optional alias-to-canonical label mappings."""
    if not path.is_file():
        return {}
    frame = pd.read_csv(path, dtype=str)
    if not {"alias", "canonical"}.issubset(frame):
        raise ValueError(f"{path} requires alias and canonical columns")
    result: dict[str, str] = {}
    for raw, normalized in zip(frame["alias"], frame["canonical"]):
        alias, canonical = label_text(raw), label_text(normalized)
        if alias is None or canonical is None:
            raise ValueError(f"Empty synonym mapping in {path}")
        if result.setdefault(alias, canonical) != canonical:
            raise ValueError(f"Conflicting synonym mapping for {alias!r}")
    return result


def load_site_lookup(path: Path) -> dict[str, dict[str, Any]]:
    """Read optional trusted site-level sources for habitat and elevation."""
    if not path.is_file():
        return {}
    frame = renamed_columns(pd.read_csv(path, dtype=str))
    if "site_id" not in frame:
        raise ValueError(f"{path} requires a site_id column")
    result: dict[str, dict[str, Any]] = {}
    for row in frame.to_dict("records"):
        site = text_or_none(row["site_id"])
        if site is None or site in result:
            raise ValueError(f"Missing or duplicate site_id in {path}")
        result[site] = {key: row.get(key) for key in ("habitat", "altitude_m")}
    return result


def _number(value: Any, limit: int | None = None) -> float | None:
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) and (limit is None or abs(number) <= limit) else None


def _resolved_label(value: Any, aliases: dict[str, str]) -> str | None:
    label = label_text(value)
    visited = set()
    while label in aliases and aliases[label] != label:
        if label in visited:
            raise ValueError(f"Cycle in label synonyms at {label!r}")
        visited.add(label)
        label = aliases[label]
    return label


def _metadata(record: dict[str, Any], sites: dict[str, dict[str, Any]], flags: set[str]) -> None:
    for field in ("site_id", "habitat", "season"):
        record[field] = text_or_none(record[field])
    timestamp = pd.to_datetime(record["timestamp"], utc=True, errors="coerce")
    record["timestamp"] = None if pd.isna(timestamp) else timestamp.to_pydatetime()
    for field, maximum in (("lat", 90), ("lon", 180), ("altitude_m", None)):
        raw = record[field]
        record[field] = _number(raw, maximum)
        if record[field] is None and text_or_none(raw) is not None:
            flags.add(f"invalid:{field}")
    lookup = sites.get(record["site_id"], {})
    for field, convert in (("habitat", text_or_none), ("altitude_m", _number)):
        if record[field] is None:
            value = convert(lookup.get(field))
            if value is not None:
                record[field] = value
                flags.add(f"imputed:{field}:site_id")
    flags.update(f"missing:{field}" for field in METADATA_FIELDS if record[field] is None)


def clean_manifest(
    frame: pd.DataFrame, *, synonyms: dict[str, str] | None = None,
    site_lookup: dict[str, dict[str, Any]] | None = None,
    column_mapping: dict[str, str] | None = None, root: Path = ROOT,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Keep corrupt rows flagged, drop byte duplicates, and report per-column missingness."""
    normalized = renamed_columns(frame, column_mapping)
    required = {"id", "event_id", "modality", "path", "split", "source_dataset"}
    if not required.issubset(normalized):
        raise ValueError(f"Missing required manifest columns {sorted(required - set(normalized))}")
    canonical = normalized.reindex(columns=list(ManifestRow.model_fields))
    checksums: dict[str, str] = {}
    signatures: dict[tuple[float, str], list[dict[str, Any]]] = defaultdict(list)
    duplicates = []
    corrupt = []
    missing_files = []
    rows = []
    input_missing = {name: int(canonical[name].isna().sum()) for name in canonical}
    for row in canonical.to_dict("records"):
        for field in sorted(required):
            value = text_or_none(row[field])
            if value is None:
                raise ValueError(f"Missing required field {field!r} for manifest record {row.get('id')!r}")
            row[field] = value
        row["modality"] = row["modality"].casefold()
        row["split"] = row["split"].casefold()
        flag_value = row["quality_flags"]
        if hasattr(flag_value, "tolist"):
            flag_value = flag_value.tolist()
        flags = set(flag_value if isinstance(flag_value, (tuple, list)) else (text_or_none(flag_value) or "").split("|"))
        flags.discard("")
        row["label"] = _resolved_label(row["label"], synonyms or {})
        row["synthetic_pairing"] = str(row["synthetic_pairing"]).strip().casefold() in {"true", "1"}
        _metadata(row, site_lookup or {}, flags)
        path = root / row["path"]
        if not path.is_file():
            flags.add("missing_file")
            missing_files.append(row["id"])
        else:
            try:
                checksum = _file_hash(path)
                if checksum in checksums:
                    duplicates.append({"id": row["id"], "kept_id": checksums[checksum]})
                    continue
                checksums[checksum] = row["id"]
                if path.stat().st_size == 0:
                    flags.add("zero_length")
                    raise ValueError("Zero-length file")
                if row["modality"] == "audio":
                    signature = _audio_signature(path)
                    signatures[signature].append(row)
                elif row["modality"] == "image":
                    with Image.open(path) as image:
                        image.verify()
                    with Image.open(path) as image:
                        image.load()
            except (OSError, ValueError, RuntimeError) as exc:
                if isinstance(exc, RuntimeError) and "Install soundfile" in str(exc):
                    raise
                flags.add("corrupt_media")
                corrupt.append({"id": row["id"], "error": str(exc)})
        row["quality_flags"] = sorted(flags)
        rows.append(row)
    near_count = 0
    for related in signatures.values():
        if len(related) > 1:
            near_count += len(related)
            for index, row in enumerate(related):
                row["quality_flags"].append("near_duplicate_audio")
                if index:
                    row["quality_flags"].append("near_duplicate_secondary")
    cleaned = manifest_frame(rows)
    validate_manifest(cleaned)
    counts = Counter(label for label in cleaned["label"].dropna() if not is_noise_label(label))
    missing = {name: int(cleaned[name].isna().sum()) for name in cleaned}
    return cleaned, {
        "rows_in": len(frame), "rows_out": len(cleaned), "duplicates_removed": len(duplicates),
        "duplicates": duplicates, "near_duplicate_audio_rows": near_count,
        "corrupt_files": len(corrupt), "corrupt_records": corrupt,
        "missing_files": len(missing_files), "missing_file_ids": missing_files,
        "missing_values_before_clean": input_missing, "missing_value_counts": missing,
        "missing_values_total": sum(missing.values()),
        "missing_value_rates": {name: count / len(cleaned) for name, count in missing.items()},
        "class_counts": dict(sorted(counts.items())),
        "imbalance_ratio": max(counts.values()) / min(counts.values()) if counts else None,
    }
