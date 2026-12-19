"""Read dashboard artifacts and apply shared event and media filters."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

STATES = ("known", "novel", "noise", "ambiguous")
MODALITIES = ("audio", "image")
ARTIFACTS = {
    "predictions": "predictions.json", "clusters": "clusters.json", "metrics": "metrics.json",
    "audit": "data_audit.json", "ablation": "ablation_per_event.parquet",
    "coordinates": "embedding_2d.parquet", "diversity": "diversity_report.json",
    "queue": "investigation_queue.csv", "adaptation": "adaptation_log.json", "adaption": "adaption_log.json",
    "adaptation_demo": "adaptation_before_after.json", "audio_evidence": "audio_evidence.json",
}
PRODUCERS = {
    "predictions": "python -m src.pipeline --stub", "manifest": "python -m src.pipeline --stub",
    "clusters": "python -m src.pipeline --stage cluster", "metrics": "python evaluate.py --fast",
    "audit": "python -m src.ingest.build --dataset demo", "ablation": "python -m src.evaluate --fusion",
    "coordinates": "python -m src.pipeline --stage cluster", "diversity": "python -m src.pipeline --stage predict",
    "queue": "python -m src.pipeline --stage explain", "adaptation": "python scripts/adaptation_demo.py",
    "adaption": "python -m src.pipeline --stage adaption", "adaptation_demo": "python scripts/adaptation_demo.py",
    "audio_evidence": "python -m src.noise",
}
FIGURES = {
    "reliability": ("reliability_diagram.png", "python evaluate.py --fast"),
    "selective": ("selective_prediction.png", "python evaluate.py --fast"),
    "adaptation": ("adaptation_before_after.png", "python scripts/adaptation_demo.py"),
}


def file_version(path: Path) -> tuple[int, int]:
    """Return file characteristics that invalidate a cached read after publication."""
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


@st.cache_data(show_spinner=False, max_entries=64)
def read_artifact(path: Path, version: tuple[int, int]) -> Any:
    """Read saved records indexed by path and file version."""
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype={"event_id": str})


def missing_message(key: str) -> str:
    """Name the command that produces an unavailable artifact."""
    name = "data/manifest.parquet" if key == "manifest" else ARTIFACTS[key]
    return f"{name} is unavailable. Run {PRODUCERS[key]} to generate it."


@dataclass(frozen=True)
class DashboardData:
    """One consistent set of submitted or live display artifacts."""

    root: Path
    output: Path
    media: pd.DataFrame
    predictions: dict[str, dict]
    artifacts: dict[str, Any]
    errors: dict[str, str]
    stub: bool

    @property
    def clusters(self) -> list[dict]:
        """Return candidate clusters from the active snapshot."""
        payload = self.artifacts.get("clusters") or {}
        return payload.get("clusters", []) if isinstance(payload, dict) else []

    def media_path(self, row: Mapping) -> Path:
        """Resolve a manifest-listed media file without scanning any dataset."""
        return self.root / Path(row["path"])

    def figure(self, name: str) -> Path | None:
        """Locate a published figure from the selected or submitted snapshot."""
        filename, _ = FIGURES[name]
        paths = (self.output / "figures" / filename, self.root / "outputs" / "figures" / filename)
        return next((path for path in paths if path.is_file()), None)


def load_dashboard(root: Path, output: Path | None = None) -> DashboardData:
    """Load optional artifacts independently so missing files leave other views usable."""
    output = output or root / "outputs"
    artifacts, errors = {}, {}
    sources = {key: output / name for key, name in ARTIFACTS.items()}
    sources["manifest"] = root / "data" / "manifest.parquet"
    for key, path in sources.items():
        if not path.is_file():
            continue
        try:
            artifacts[key] = read_artifact(path, file_version(path))
        except (OSError, ValueError, ImportError, TypeError) as exc:
            errors[key] = f"Could not read {path.name} ({exc}). {missing_message(key)}"

    media = artifacts.pop("manifest", pd.DataFrame())
    columns = ("id", "event_id", "modality", "path", "site_id", "habitat", "timestamp")
    if not set(columns) <= set(media.columns):
        if len(media.columns):
            errors["manifest"] = "The manifest is missing required dashboard columns. " + missing_message("manifest")
        media = pd.DataFrame(columns=columns)
    media = media.assign(timestamp=pd.to_datetime(media["timestamp"], utc=True, errors="coerce"))
    media = media.assign(date=media["timestamp"].dt.date)
    for column in ("id", "event_id"):
        media[column] = media[column].astype(str)

    payload = artifacts.get("predictions", {})
    rows = payload.get("predictions", []) if isinstance(payload, dict) else None
    predictions = {}
    if not isinstance(rows, list):
        errors["predictions"] = "Expected a predictions array. " + missing_message("predictions")
    else:
        for row in rows:
            if (not isinstance(row, dict) or not isinstance(row.get("event_id"), str)
                    or row.get("state") not in STATES or row["event_id"] in predictions):
                errors["predictions"] = "Predictions contain a malformed or repeated event. " + missing_message("predictions")
                predictions = {}
                break
            predictions[row["event_id"]] = row
    return DashboardData(root, output, media, predictions, artifacts, errors,
                         bool(isinstance(payload, dict) and payload.get("stub")))


@dataclass(frozen=True)
class Filters:
    """Empty selections mean all values. Date bounds are inclusive and use UTC."""

    states: tuple[str, ...] = ()
    species: tuple[str, ...] = ()
    sites: tuple[str, ...] = ()
    habitats: tuple[str, ...] = ()
    modalities: tuple[str, ...] = ()
    confidence: tuple[float, float] = (0, 1)
    clusters: tuple[int, ...] = ()
    dates: tuple[date, date] | None = None


@dataclass(frozen=True)
class View:
    """The filtered event records and matching media."""

    data: DashboardData
    events: dict[str, dict]
    media: pd.DataFrame
    filters: Filters = field(default_factory=Filters)

    def rows(self, modality: str, event_ids: set[str] | None = None) -> pd.DataFrame:
        """Select filtered media for a modality and optionally a candidate group."""
        mask = self.media["modality"].eq(modality)
        if event_ids is not None:
            mask &= self.media["event_id"].isin(event_ids)
        return self.media.loc[mask]


def apply_filters(data: DashboardData, filters: Filters = Filters()) -> View:
    """Filter media context first, then apply prediction and modality availability filters."""
    media = data.media
    for column, selected in (("site_id", filters.sites), ("habitat", filters.habitats)):
        if selected:
            media = media.loc[media[column].isin(selected)]
    if filters.dates:
        start, end = filters.dates
        media = media.loc[media["date"].map(lambda value: pd.notna(value) and start <= value <= end)]
    available = media.groupby("event_id")["modality"].agg(set).to_dict()
    context_filter = bool(filters.sites or filters.habitats or filters.dates or filters.modalities)
    requested = set(filters.modalities)
    events = {
        key: row for key, row in data.predictions.items()
        if (not context_filter or (key in available and requested <= available[key]))
        and (not filters.states or row["state"] in filters.states)
        and (not filters.species or (row.get("species") or "No known species") in filters.species)
        and (not filters.clusters or row.get("cluster_id", -1) in filters.clusters)
        and filters.confidence[0] <= float(row.get("confidence") or 0) <= filters.confidence[1]
    }
    return View(data, events, media.loc[media["event_id"].isin(events)], filters)


def queue_for(view: View) -> pd.DataFrame:
    """Return eligible published queue rows, sorted by descending priority."""
    queue = view.data.artifacts.get("queue")
    fields = ["event_id", "cluster_id", "state", "priority", "top_reasons"]
    if not isinstance(queue, pd.DataFrame) or not set(fields) <= set(queue):
        return pd.DataFrame(columns=fields)
    sorted_queue = queue.loc[queue["event_id"].astype(str).isin(view.events), fields].copy()
    sorted_queue["priority"] = pd.to_numeric(sorted_queue["priority"], errors="coerce")
    return sorted_queue.sort_values(["priority", "event_id"], ascending=[False, True], na_position="last")


def visible_clusters(view: View) -> list[dict]:
    """Select cluster records intersecting the filtered event roster."""
    return [item for item in view.data.clusters if set(item.get("member_event_ids", ())) & view.events.keys()]


def alternatives(data: DashboardData, event_id: str) -> dict[str, dict]:
    """Read one event's optional precomputed modality-only predictions."""
    table = data.artifacts.get("ablation")
    if not isinstance(table, pd.DataFrame) or "event_id" not in table:
        return {}
    result = {}
    for row in table.loc[table["event_id"].astype(str).eq(event_id)].to_dict("records"):
        arm = row.get("arm", row.get("mode", row.get("modality")))
        if isinstance(arm, str):
            name = arm.casefold().replace(" ", "_").replace("-", "_").removesuffix("_only")
            if name in MODALITIES:
                result[name] = row
        else:
            for name in MODALITIES:
                values = row.get(f"{name}_only")
                if isinstance(values, Mapping):
                    result[name] = dict(values)
                elif isinstance(values, str) and values.startswith("{"):
                    try:
                        result[name] = json.loads(values)
                    except ValueError:
                        pass
                elif f"{name}_confidence" in row:
                    result[name] = {key: row[f"{name}_{key}"] for key in ("species", "confidence", "state", "top_k")
                                    if f"{name}_{key}" in row}
    return result
