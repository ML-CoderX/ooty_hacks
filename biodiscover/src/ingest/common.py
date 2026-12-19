"""Helpers shared by dataset adapters and the data build."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

from ..config import ROOT
from ..schema import ManifestRow, Modality, Split, atomic_write

AUDIO_SUFFIXES = {".wav", ".ogg", ".flac", ".mp3", ".opus", ".m4a", ".aiff"}
COLUMN_ALIASES = {
    "record_id": "id", "event": "event_id", "media_path": "path",
    "file_path": "path", "filename": "path", "file_name": "path", "filepath": "path",
    "class": "label", "category": "label", "species": "label", "primary_label": "label",
    "latitude": "lat", "longitude": "lon", "lng": "lon", "elevation_m": "altitude_m",
    "elevation": "altitude_m", "altitude": "altitude_m", "site": "site_id", "location": "site_id",
    "date": "timestamp", "datetime": "timestamp", "capture_date": "timestamp",
}


def renamed_columns(frame: pd.DataFrame, aliases: dict[str, str] | None = None) -> pd.DataFrame:
    """Normalize header spelling and coalesce canonical names with their aliases."""
    names = {**COLUMN_ALIASES, **(aliases or {})}
    result = frame.copy()
    result.columns = [re.sub(r"[\s-]+", "_", str(name).strip().casefold()) for name in frame.columns]
    if not result.columns.is_unique:
        raise ValueError("Duplicate headers after normalizing column names")
    for old, new in names.items():
        if old == new or old not in result:
            continue
        if new in result:
            values = result[new].replace(r"^\s*$", pd.NA, regex=True)
            result[new] = values.combine_first(result[old])
            result = result.drop(columns=[old])
        else:
            result = result.rename(columns={old: new})
    return result


def safe_relative(value: str) -> PurePosixPath:
    """Validate a relative provider path before creating a local file."""
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or not path.parts or ".." in path.parts or any(":" in part for part in path.parts):
        raise ValueError(f"Expected a safe relative media path, got {value!r}")
    return path


def text_or_none(value: Any) -> str | None:
    """Convert a scalar metadata value to a nonempty string or null."""
    if value is None or pd.isna(value):
        return None
    value = str(value).strip()
    return None if value.casefold() in {"", "na", "n/a", "nan", "none", "null", "unknown"} else value


def label_text(value: Any) -> str | None:
    """Normalize casing and whitespace in a dataset label."""
    text = text_or_none(value)
    return " ".join(text.casefold().split()) if text else None


def stable_id(*parts: str) -> str:
    """Derive a short stable identifier from provider keys."""
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:20]


def portable_path(path: Path) -> str:
    """Store project media paths relative to the checkout where possible."""
    path = path.resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def media_row(
    path: Path, source: str, provider_key: str, modality: Modality, label: Any,
    split: Split = "train", **context: Any,
) -> dict[str, Any]:
    """Populate every manifest column for one adapter record."""
    record_id = f"{source}-{stable_id(provider_key)}"
    return {
        **dict.fromkeys(ManifestRow.model_fields),
        **context,
        "id": record_id, "event_id": record_id, "modality": modality,
        "path": portable_path(path), "label": label, "split": split,
        "source_dataset": source, "synthetic_pairing": False,
        "quality_flags": list(context.get("quality_flags", [])),
    }


def manifest_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Return the contract's columns even when an adapter has no usable rows."""
    return pd.DataFrame.from_records(rows, columns=list(ManifestRow.model_fields))


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    """Publish a UTF-8 CSV in a single atomic replace."""
    atomic_write(path, lambda out: frame.to_csv(out, index=False))
