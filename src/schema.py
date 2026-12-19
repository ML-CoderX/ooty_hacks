"""Canonical manifest and output contracts."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Literal, TypedDict

import pyarrow as pa
import pyarrow.parquet as pq

Modality = Literal["audio", "image"]
State = Literal["known", "novel", "noise", "ambiguous"]
NOISE = "__noise__"
MODALITIES = ("audio", "image")
STATES = ("known", "novel", "noise", "ambiguous")
SPLITS = ("train", "val", "test", "unlabeled")
MANIFEST = pa.schema([
    ("id", pa.string()), ("event_id", pa.string()), ("modality", pa.string()),
    ("path", pa.string()), ("label", pa.string()), ("split", pa.string()),
    ("site_id", pa.string()), ("timestamp", pa.timestamp("us", tz="UTC")),
    ("lat", pa.float64()), ("lon", pa.float64()), ("altitude_m", pa.float64()),
    ("habitat", pa.string()), ("season", pa.string()), ("source_dataset", pa.string()),
    ("synthetic_pairing", pa.bool_()), ("quality_flags", pa.list_(pa.string())),
])


class ManifestRow(TypedDict):
    id: str
    event_id: str
    modality: Modality
    path: str
    label: str | None
    split: str
    site_id: str | None
    timestamp: object
    lat: float | None
    lon: float | None
    altitude_m: float | None
    habitat: str | None
    season: str | None
    source_dataset: str
    synthetic_pairing: bool
    quality_flags: list[str]


class Candidate(TypedDict):
    species: str
    prob: float


class AudioSegment(TypedDict):
    start_s: float
    end_s: float
    label: str
    score: float


class ImageBox(TypedDict):
    record_id: str
    xyxy: list[float]
    label: str
    score: float
    detector_score: float


class Evidence(TypedDict):
    audio_segments: list[AudioSegment]
    image_boxes: list[ImageBox]


class Prediction(TypedDict):
    event_id: str
    state: State
    species: str | None
    confidence: float
    top_k: list[Candidate]
    novelty_score: float
    cluster_id: int
    modalities_used: list[Modality]
    modality_weights: dict[str, float]
    quality: dict[str, float | None]
    eco_plausibility: float
    conflict: bool
    explanation: str
    investigation_priority: float
    evidence: Evidence


class Cluster(TypedDict):
    cluster_id: int
    size: int
    member_event_ids: list[str]
    centroid_2d: list[float]
    mean_novelty: float
    sites: list[str]
    habitats: list[str]
    representative_ids: list[str]
    status: Literal["unnamed", "promoted"]
    name: str | None


def validate_manifest(rows: list[ManifestRow]) -> None:
    """Reject invalid rows and event-level leakage."""
    if not rows:
        raise ValueError("Manifest is empty.")
    ids: set[str] = set()
    events: dict[str, tuple[str, bool]] = {}
    for row in rows:
        if set(row) != set(MANIFEST.names):
            raise ValueError(f"Unexpected manifest columns in {row.get('id')!r}.")
        record_id = row["id"]
        if not record_id or not record_id.isascii() or not all(
            c.isalnum() or c in "_-" for c in record_id
        ) or record_id in ids:
            raise ValueError(f"Invalid or duplicate manifest id {record_id!r}.")
        ids.add(record_id)
        if row["modality"] not in MODALITIES or row["split"] not in SPLITS:
            raise ValueError(f"Invalid modality or split for {record_id}.")
        if not all(row[key] for key in ("event_id", "path", "source_dataset")):
            raise ValueError(f"Missing event, path, or source for {record_id}.")
        if row["synthetic_pairing"] is None or row["quality_flags"] is None:
            raise ValueError(f"Missing pairing flag or quality flags for {record_id}.")
        if row["label"] == "":
            raise ValueError(f"Use a null label for the unlabeled record {record_id}.")
        grouping = (row["split"], row["synthetic_pairing"])
        if events.setdefault(row["event_id"], grouping) != grouping:
            raise ValueError(f"Inconsistent split or pairing for {row['event_id']}.")
        for key, maximum in (("lat", 90), ("lon", 180)):
            value = row[key]
            if value is not None and not -maximum <= value <= maximum:
                raise ValueError(f"Invalid {key} for {record_id}.")


def read_manifest(path: Path) -> list[ManifestRow]:
    """Load the sole downstream input manifest."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing manifest {path}. Run python -m src.ingest first.")
    table = pq.read_table(path)
    if not table.schema.equals(MANIFEST):
        raise ValueError(f"Invalid Parquet schema in {path}. Expected {MANIFEST.names}.")
    rows = table.to_pylist()
    validate_manifest(rows)
    return rows


def group_events(rows: list[ManifestRow]) -> dict[str, list[ManifestRow]]:
    """Group records by event in stable order."""
    groups: dict[str, list[ManifestRow]] = defaultdict(list)
    for row in sorted(rows, key=lambda item: (item["event_id"], item["id"])):
        groups[row["event_id"]].append(row)
    return dict(groups)
