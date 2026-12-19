"""Deterministic configuration, fingerprints and output writing."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def config(path: Path = ROOT / "config.yaml") -> dict[str, Any]:
    """Read project settings."""
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict) or "seed" not in values:
        raise ValueError(f"Invalid config {path}. Expected mapping with seed.")
    return values


def digest(path: Path) -> str:
    """Hash a media file without loading it into memory."""
    with path.open("rb") as handle:
        sha = hashlib.sha256()
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def canonical(value: Any) -> str:
    """Return stable strict JSON for nested records and fingerprints."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def key(value: Any) -> str:
    """Fingerprint JSON-compatible data."""
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def atomic_write(path: Path, writer: Callable[[Path], None]) -> None:
    """Publish a complete artifact with a same-directory atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent)
    os.close(fd)
    temp = Path(temporary)
    try:
        writer(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    """Write strict JSON atomically."""
    data = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    atomic_write(path, lambda temporary: temporary.write_text(data, encoding="utf-8"))


def read_json(path: Path) -> Any:
    """Read UTF-8 JSON with a useful filename on failure."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
