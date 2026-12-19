"""Validate the shared manifest and prediction contracts and serialize artifacts."""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from collections.abc import Callable, Sequence
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal

import pandas as pd
import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Nonempty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Probability = Annotated[float, Field(ge=0, le=1)]
Modality = Literal["audio", "image"]
Split = Literal["train", "val", "test", "unlabeled"]
NOISE_LABEL = "__noise__"
MANIFEST_ARROW_SCHEMA = pa.schema([
    ("id", pa.string()), ("event_id", pa.string()), ("modality", pa.string()), ("path", pa.string()),
    ("label", pa.string()), ("split", pa.string()), ("site_id", pa.string()),
    ("timestamp", pa.timestamp("us", tz="UTC")), ("lat", pa.float64()), ("lon", pa.float64()),
    ("altitude_m", pa.float64()), ("habitat", pa.string()), ("season", pa.string()),
    ("source_dataset", pa.string()), ("synthetic_pairing", pa.bool_()), ("quality_flags", pa.list_(pa.string())),
])


def is_noise_label(label: str | None) -> bool:
    """Recognize both legacy background labels and named noise classes."""
    return label is not None and (label == NOISE_LABEL or label.startswith("noise:"))


class State(str, Enum):
    """The four possible outcomes for an observation."""

    KNOWN = "known"
    NOVEL = "novel"
    NOISE = "noise"
    AMBIGUOUS = "ambiguous"


class Contract(BaseModel):
    """Reject extra fields, NaNs, and infinite numeric values."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ManifestRow(Contract):
    """One recording or image within an observation event."""

    id: Nonempty
    event_id: Nonempty
    modality: Modality
    path: Nonempty
    label: Nonempty | None
    split: Split
    site_id: Nonempty | None
    timestamp: datetime | None
    lat: Annotated[float, Field(ge=-90, le=90)] | None
    lon: Annotated[float, Field(ge=-180, le=180)] | None
    altitude_m: float | None
    habitat: Nonempty | None
    season: Nonempty | None
    source_dataset: Nonempty
    synthetic_pairing: bool
    quality_flags: list[Nonempty]


class Candidate(Contract):
    """A known species hypothesis and its score."""

    species: Nonempty
    prob: Probability


class AudioSegment(Contract):
    """Audio evidence over a nonempty interval in seconds."""

    start_s: Annotated[float, Field(ge=0)]
    end_s: Annotated[float, Field(gt=0)]
    label: Nonempty | None = None
    kind: Literal["biological", "noise", "overlap"] | None = None
    score: Probability

    @model_validator(mode="after")
    def check_interval(self) -> AudioSegment:
        """Require positive interval duration."""
        if self.end_s <= self.start_s:
            raise ValueError("end_s must be greater than start_s")
        if self.kind is None and self.label is None:
            raise ValueError("Audio evidence requires a kind or a legacy label")
        return self


class ImageBox(Contract):
    """Image evidence with normalized left, top, right, and bottom coordinates."""

    record_id: Nonempty
    xyxy: tuple[Probability, Probability, Probability, Probability]
    label: Nonempty
    score: Probability
    detector_score: Probability | None = None
    x: Probability | None = None
    y: Probability | None = None
    w: Probability | None = None
    h: Probability | None = None

    @model_validator(mode="after")
    def check_bounds(self) -> ImageBox:
        """Require a rectangle with positive area."""
        x0, y0, x1, y1 = self.xyxy
        if x0 >= x1 or y0 >= y1:
            raise ValueError("xyxy must describe a box with positive area")
        dimensions = (self.x, self.y, self.w, self.h)
        expected = (x0, y0, x1 - x0, y1 - y0)
        if any(value is not None for value in dimensions) and any(
            value is None or not math.isclose(value, reference, abs_tol=1e-6)
            for value, reference in zip(dimensions, expected)
        ):
            raise ValueError("x, y, w, h must all be present and agree with xyxy")
        return self


class Evidence(Contract):
    """Region or segment evidence supporting an event decision."""

    audio_segments: list[AudioSegment]
    image_boxes: list[ImageBox]


class ModalityWeights(Contract):
    """Normalized fusion weights with both modality keys."""

    audio: Probability
    image: Probability


class Quality(Contract):
    """Available quality measurements for the event."""

    audio_snr_db: float | None
    image_blur: Probability | None
    image_occlusion: Probability | None
    audio_biological_fraction: Probability | None = None
    image_brightness: Probability | None = None


class ConflictDetails(Contract):
    """Confident claims and the pooled margin used to resolve them."""

    audio: Candidate
    image: Candidate
    posterior_margin: Probability
    resolution: Literal["ambiguous", "kept_with_penalty", "separate_subjects", "open_set_abstention"]


class NoveltyEvidence(Contract):
    """The per-media gate observation behind an event's open-set decision."""

    record_id: Nonempty
    modality: Modality
    candidate_class: Nonempty
    score: Probability
    threshold: Probability
    reason_code: Nonempty
    knn_distance: Annotated[float, Field(ge=0)] | None = None


class ImageFrameEvidence(Contract):
    """Saved, per-frame quality and the image noise-gate decision."""

    record_id: Nonempty
    animal_probability: Probability | None = None
    blur: Probability | None = None
    occlusion: Probability | None = None
    empty: bool | None = None


class ExplanationInputs(Contract):
    """Optional upstream evidence that cannot be recovered from a pooled score."""

    novelty_gates: list[NoveltyEvidence] = Field(default_factory=list)
    image_animal_probability: Probability | None = None
    ecology_components: dict[Literal["habitat", "altitude", "season", "time"], Probability] = Field(default_factory=dict)
    weight_drivers: dict[Modality, Literal["audio_snr_db", "audio_biological_fraction",
                                             "image_blur", "image_occlusion", "image_brightness"]] = Field(default_factory=dict)
    human_confirmed: bool = False
    image_frames: list[ImageFrameEvidence] = Field(default_factory=list)


class Prediction(Contract):
    """One schema-valid decision per event."""

    event_id: Nonempty
    state: State
    species: Nonempty | None
    confidence: Probability
    top_k: list[Candidate]
    novelty_score: Probability
    cluster_id: Annotated[int, Field(ge=-1)]
    modalities_used: list[Modality]
    modality_weights: ModalityWeights
    quality: Quality
    eco_plausibility: Probability
    conflict: bool
    explanation: Nonempty
    investigation_priority: Probability
    evidence: Evidence
    top_k_fused: list[Candidate] = Field(default_factory=list)
    top_k_final: list[Candidate] = Field(default_factory=list)
    conflict_details: ConflictDetails | None = None
    eco_surprise: bool = False
    ecology_flags: list[Nonempty] = Field(default_factory=list)
    explanation_inputs: ExplanationInputs = Field(default_factory=ExplanationInputs)
    evidence_breakdown: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_event(self) -> Prediction:
        """Require an outcome, evidence, and weights that agree."""
        if (self.state is State.KNOWN) != (self.species is not None):
            raise ValueError("species must be present exactly when state is known")
        if self.cluster_id != -1 and self.state is State.NOISE:
            raise ValueError("noise events cannot reference a candidate cluster")
        if len(set(self.modalities_used)) != len(self.modalities_used):
            raise ValueError("modalities_used must have distinct values")
        weights = self.modality_weights.model_dump()
        if any(weight != 0 for modality, weight in weights.items() if modality not in self.modalities_used):
            raise ValueError("unused modalities must have zero weight")
        if not math.isclose(sum(weights.values()), float(bool(self.modalities_used)), abs_tol=1e-6):
            raise ValueError("weights must sum to one when a modality is used, or zero otherwise")
        if self.evidence.audio_segments and "audio" not in self.modalities_used:
            raise ValueError("audio evidence requires the audio modality")
        if self.evidence.image_boxes and "image" not in self.modalities_used:
            raise ValueError("image evidence requires the image modality")
        if self.eco_surprise and self.state is not State.KNOWN:
            raise ValueError("ecological surprise requires a known species")
        if self.conflict_details is not None and self.conflict != (self.conflict_details.resolution != "separate_subjects"):
            raise ValueError("conflict details must agree with the conflict flag")
        return self


class AdaptionProfile(Contract):
    """Provider-generated cluster context awaiting human review."""

    summary: Nonempty
    source_url: Nonempty
    verified: Literal[False] = False
    dataset_id: Nonempty
    run_id: Nonempty


class ClusterRecord(Contract):
    """Candidate group of related novel events."""

    cluster_id: Annotated[int, Field(ge=0)]
    size: Annotated[int, Field(ge=1)]
    member_event_ids: list[Nonempty]
    centroid_2d: tuple[float, float]
    mean_novelty: Probability
    sites: list[Nonempty]
    habitats: list[Nonempty]
    representative_ids: list[Nonempty]
    status: Literal["unnamed", "promoted", "rejected"]
    name: Nonempty | None
    adaption_profile: AdaptionProfile | None = None
    environmental_artifact: bool = False
    artifact_reasons: list[Nonempty] = Field(default_factory=list)
    rejection_reason: Nonempty | None = None

    @model_validator(mode="after")
    def check_members(self) -> ClusterRecord:
        """Require unique members and representatives from the cluster."""
        members = set(self.member_event_ids)
        if self.size != len(members) or self.size != len(self.member_event_ids):
            raise ValueError("size must equal the count of unique member events")
        if not set(self.representative_ids).issubset(members):
            raise ValueError("all representative IDs must belong to the cluster")
        if (self.status == "promoted") != (self.name is not None):
            raise ValueError("name must be present exactly when status is promoted")
        if self.environmental_artifact != bool(self.artifact_reasons):
            raise ValueError("environmental artifacts require at least one reason")
        if (self.status == "rejected") != (self.rejection_reason is not None):
            raise ValueError("rejection_reason must be present exactly when status is rejected")
        return self


def validate_manifest(df: pd.DataFrame) -> list[ManifestRow]:
    """Validate exact columns, each row, distinct record IDs, and event splits."""
    expected = set(ManifestRow.model_fields)
    if not df.columns.is_unique or set(df.columns) != expected:
        missing, extra = sorted(expected - set(df.columns)), sorted(set(df.columns) - expected)
        raise ValueError(f"Invalid manifest columns. Missing={missing}, extra={extra}.")
    if df.empty:
        raise ValueError("Manifest must contain at least one media record")
    records = df.astype(object).where(df.notna(), None).to_dict(orient="records")
    for record in records:
        flags = record["quality_flags"]
        if hasattr(flags, "tolist"):
            record["quality_flags"] = flags.tolist()
    rows = [ManifestRow.model_validate(record) for record in records]
    if len({row.id for row in rows}) != len(rows):
        raise ValueError("Manifest record IDs must be unique")
    event_context: dict[str, tuple[Split, bool]] = {}
    for row in rows:
        context = (row.split, row.synthetic_pairing)
        if event_context.setdefault(row.event_id, context) != context:
            raise ValueError(f"Event {row.event_id} has inconsistent split or pairing")
    return rows


def validate_predictions(records: Sequence[Prediction | dict[str, Any]]) -> list[Prediction]:
    """Validate predictions and reject repeated event IDs."""
    predictions = [
        Prediction.model_validate(record.model_dump() if isinstance(record, Prediction) else record)
        for record in records
    ]
    if len({item.event_id for item in predictions}) != len(predictions):
        raise ValueError("Predictions must have one record per event ID")
    return predictions


def atomic_write(path: Path, writer: Callable[[Path], Any]) -> None:
    """Write to a temporary sibling and publish a complete file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, filename = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(descriptor)
    temporary = Path(filename)
    try:
        writer(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path: Path, value: dict[str, Any]) -> None:
    """Write UTF-8 JSON without nonstandard numeric values."""
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    atomic_write(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))


def save_predictions(
    records: Sequence[Prediction | dict[str, Any]], path: Path | str, *, stub: bool = False,
) -> tuple[Path, Path]:
    """Write both formats using a destination directory or a JSON/CSV filename."""
    destination = Path(path)
    if destination.suffix.lower() not in {".json", ".csv"}:
        destination /= "predictions.json"
    json_path, csv_path = destination.with_suffix(".json"), destination.with_suffix(".csv")
    validated = validate_predictions(records)
    items = [item.model_dump(mode="json") for item in validated]
    save_json(json_path, {"stub": stub, "predictions": items})

    def write_csv(temporary: Path) -> None:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=[*Prediction.model_fields, "stub"])
            writer.writeheader()
            for item in items:
                row = {name: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list, bool)) else value
                       for name, value in item.items()}
                writer.writerow({**row, "stub": json.dumps(stub)})

    atomic_write(csv_path, write_csv)
    return json_path, csv_path
