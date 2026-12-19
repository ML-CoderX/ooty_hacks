"""Build deterministic, auditable explanations and rank observations for review."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from pandas import DataFrame

from .config import ProjectConfig, get_config
from .ecology import event_context
from .explain_text import render_explanation
from .fusion import quality_features
from .ingest.esc50 import NOISE_CLASSES
from .schema import (AudioSegment, ClusterRecord, ManifestRow, Prediction, State, atomic_write, is_noise_label,
                     validate_manifest, validate_predictions)

PRIORITY_WEIGHTS = {"novelty": 0.35, "cluster_support": 0.25, "evidence_quality": 0.15,
                    "eco_unusualness": 0.15, "recurrence": 0.10}
QUALITY_FIELDS = {"audio": ("audio_snr_db", "audio_biological_fraction"),
                  "image": ("image_blur", "image_occlusion", "image_brightness")}
UNIDENTIFIED = {"unknown", "unidentified", "unlabeled"}


def _windows(prediction: Prediction) -> dict[str, Any] | None:
    windows = prediction.evidence.audio_segments
    if not windows:
        return None

    def kind(window: AudioSegment) -> str:
        if window.kind:
            return window.kind
        label = (window.label or "").casefold().replace(" ", "_")
        if is_noise_label(label) or label in NOISE_CLASSES | {"background", "background_noise", "silence"}:
            return "noise"
        return "unidentified" if label in UNIDENTIFIED else "biological"

    def strongest(candidates: Sequence[AudioSegment]) -> dict | None:
        best = max(candidates, key=lambda segment: (segment.score, -segment.start_s, -segment.end_s), default=None)
        return best.model_dump(mode="json") if best is not None else None

    biological = [window for window in windows if kind(window) in {"biological", "overlap"}]
    noise = [window for window in windows if kind(window) == "noise"]
    overlaps = sum(kind(window) == "overlap" for window in windows)
    return {"window_count": len(windows), "biological_windows": len(biological), "noise_windows": len(noise),
            "unclassified_windows": len(windows) - len(biological) - len(noise),
            "overlap_windows": overlaps, "best_biological": strongest(biological), "best_noise": strongest(noise)}


def _image(prediction: Prediction) -> dict[str, Any] | None:
    if "image" not in prediction.modalities_used:
        return None
    tiles = [box for box in prediction.evidence.image_boxes if box.x is not None]
    counts = Counter(box.label for box in tiles)
    candidates = [name for name in counts if name.casefold() not in UNIDENTIFIED]
    label = prediction.species or min(candidates, key=lambda name: (-counts[name], name), default=None)
    return {"animal_probability": prediction.explanation_inputs.image_animal_probability,
            "tile_count": len(tiles), "agreeing_tiles": counts.get(label, 0), "tile_label": label,
            "blur": prediction.quality.image_blur, "occlusion": prediction.quality.image_occlusion,
            "brightness": prediction.quality.image_brightness}


def _modalities(prediction: Prediction) -> dict[str, Any]:
    result = {}
    for modality, fields in QUALITY_FIELDS.items():
        if modality not in prediction.modalities_used:
            continue
        values = prediction.quality.model_dump()
        measurements = {key: values[key] for key in fields if values[key] is not None}
        feature_scores = [float(score) for key, score in zip(fields, quality_features(modality, prediction.quality))
                          if key in measurements]
        weight = getattr(prediction.modality_weights, modality)
        driver = prediction.explanation_inputs.weight_drivers.get(modality)
        result[modality] = {"weight": weight, "quality_measurements": measurements,
                            "quality_score": mean(feature_scores) if feature_scores else None,
                            "weight_driver": driver if driver in measurements else None}
    return result


def _novelty(prediction: Prediction) -> dict[str, Any]:
    gates = [item for item in prediction.explanation_inputs.novelty_gates
             if item.modality in prediction.modalities_used]
    preferred = {"high_novelty"} if prediction.state is State.NOVEL else {"borderline", "low_margin", "high_novelty"}
    if prediction.state is State.KNOWN:
        preferred = {"ok"}
    chosen = min(gates, key=lambda item: (
        item.reason_code not in preferred,
        bool(prediction.species and item.candidate_class != prediction.species),
        -getattr(prediction.modality_weights, item.modality), -item.score, item.record_id,
    ), default=None)
    return {"score": prediction.novelty_score, "gate": chosen.model_dump(mode="json") if chosen else None,
            "modality_gates": [item.model_dump(mode="json") for item in gates]}


def _ecology(prediction: Prediction, rows: Sequence[ManifestRow]) -> dict[str, Any]:
    context = event_context(rows)
    values = {"habitat": context.habitat, "altitude": context.altitude, "season": context.season, "time": context.hour}
    components = prediction.explanation_inputs.ecology_components
    available = {key: value for key, value in components.items() if values[key] is not None}
    strongest = min if prediction.eco_surprise or prediction.eco_plausibility < 0.5 else max
    driver = strongest(sorted(available), key=available.get, default=None)
    return {"plausibility": prediction.eco_plausibility, "surprise": prediction.eco_surprise,
            "driver": driver, "context": values, "components": components, "flags": prediction.ecology_flags,
            "measured": bool(components or prediction.eco_surprise or
                             (prediction.species and prediction.eco_plausibility != 0.5)),
            "synthetic": context.synthetic}


def _cluster_summary(cluster: ClusterRecord, by_event: dict[str, list[ManifestRow]]) -> dict[str, Any]:
    days = sorted({row.timestamp.date().isoformat() for event in cluster.member_event_ids
                   for row in by_event.get(event, []) if row.timestamp is not None})
    sites = sorted(set(cluster.sites))
    return {"cluster_id": cluster.cluster_id, "size": cluster.size, "sites": sites, "site_count": len(sites),
            "days": days, "day_count": len(days), "environmental_artifact": cluster.environmental_artifact,
            "artifact_reasons": cluster.artifact_reasons}


def investigation_priority(prediction: Prediction, modalities: dict, cluster: dict | None, *,
                           max_size: int, max_recurrence: int, config: ProjectConfig) -> dict[str, Any]:
    """Score 0.35 novelty + 0.25 cluster support + 0.15 quality + 0.15 ecology + 0.10 recurrence.

    Cluster support is log1p(size) divided by log1p(max eligible size) for groups
    of two or more. Recurrence divides distinct site and calendar-day counts
    combined by the largest eligible total. Singletons and unclustered events
    get zero support and recurrence. Quality averages observed quality for
    modalities with fusion weight at least 0.25, or zero with no measurements.
    Ecology is one minus plausibility for a confident ecological surprise and
    0.5 otherwise. Noise and environmental artifacts are excluded at zero.
    """
    size = (cluster.get("size") or 0) if cluster else 0
    recurrence = cluster["site_count"] + cluster["day_count"] if size > 1 else 0
    quality = [item["quality_score"] for item in modalities.values()
               if item["weight"] >= 0.25 and item["quality_score"] is not None]
    surprise = (prediction.state == State.KNOWN and prediction.eco_surprise
                and prediction.confidence >= config.thresholds.known_probability)
    components = {
        "novelty": prediction.novelty_score,
        "cluster_support": min(1.0, math.log1p(size) / math.log1p(max(max_size, 1))) if size > 1 else 0.0,
        "evidence_quality": mean(quality) if quality else 0.0,
        "eco_unusualness": 1 - prediction.eco_plausibility if surprise else 0.5,
        "recurrence": min(1.0, recurrence / max_recurrence) if max_recurrence else 0.0,
    }
    excluded = ("noise" if prediction.state == State.NOISE else "environmental_artifact"
                if cluster and cluster["environmental_artifact"] else None)
    contributions = {name: value * PRIORITY_WEIGHTS[name] for name, value in components.items()}
    descriptions = {"novelty": "Novelty", "cluster_support": "Cluster support", "evidence_quality": "Evidence quality",
                    "eco_unusualness": "Ecological surprise", "recurrence": "Site or day recurrence"}
    reasons = sorted((name for name, value in contributions.items()
                      if value > 0 and (name != "eco_unusualness" or surprise)),
                     key=lambda key: (-contributions[key], key))
    return {"value": 0.0 if excluded else min(1.0, sum(contributions.values())),
            "components": components, "weights": PRIORITY_WEIGHTS.copy(), "weighted_terms": contributions,
            "excluded_reason": excluded, "max_cluster_size": max_size, "max_site_day_count": max_recurrence,
            "top_reasons": [excluded.replace("_", " ").capitalize()] if excluded else
            [f"{descriptions[name]} {components[name]:.2f}" for name in reasons[:3]] or ["Limited recorded evidence"]}


def explain_all(
    predictions: Sequence[Prediction | dict[str, Any]], manifest: DataFrame | None = None, *,
    clusters: Sequence[ClusterRecord] = (), config: ProjectConfig | None = None, stub: bool = False,
) -> list[Prediction]:
    """Return a fully explained copy of every prediction using the supplied artifact snapshots."""
    config = config or get_config()
    items = validate_predictions(predictions)
    by_event = defaultdict(list)
    if manifest is not None:
        for row in validate_manifest(manifest):
            by_event[row.event_id].append(row)
    summaries = {cluster.cluster_id: _cluster_summary(cluster, by_event) for cluster in clusters}
    used_ids = {item.cluster_id for item in items if item.state != State.NOISE}
    eligible = [group for cluster_id, group in summaries.items() if cluster_id in used_ids
                and group["size"] > 1 and not group["environmental_artifact"]]
    max_size = max((group["size"] for group in eligible), default=1)
    max_recurrence = max((group["site_count"] + group["day_count"] for group in eligible), default=0)

    result = []
    for item in items:
        cluster = summaries.get(item.cluster_id)
        if cluster is None and item.cluster_id >= 0:
            cluster = {"cluster_id": item.cluster_id, "size": None, "site_count": 0,
                       "day_count": 0, "environmental_artifact": False}
        modalities = _modalities(item)
        priority = investigation_priority(item, modalities, cluster, max_size=max_size,
                                          max_recurrence=max_recurrence, config=config)
        evidence = {
            "outcome": {"state": item.state.value, "species": item.species, "confidence": item.confidence,
                        "stub": stub, "human_confirmed": item.explanation_inputs.human_confirmed
                        or item.explanation == "human_confirmed"},
            "modalities": modalities, "audio": _windows(item), "image": _image(item),
            "novelty": _novelty(item), "conflict": {"flagged": item.conflict, "details":
                                                   item.conflict_details.model_dump(mode="json") if item.conflict_details else None},
            "ecology": _ecology(item, by_event[item.event_id]), "cluster": cluster, "priority": priority,
        }
        explanation, mentions = render_explanation(evidence)
        evidence["numeric_mentions"] = mentions
        result.append(item.model_copy(update={
            "explanation": explanation, "evidence_breakdown": evidence, "investigation_priority": priority["value"],
        }))
    return result


def write_investigation_queue(predictions: Sequence[Prediction], config: ProjectConfig) -> Path:
    """Write eligible observations sorted by descending priority and ascending event ID."""
    path = config.paths.outputs / "investigation_queue.csv"

    def write(temporary: Path) -> None:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("event_id", "cluster_id", "state", "priority", "top_reasons"))
            ranked = sorted(predictions, key=lambda item: (-item.investigation_priority, item.event_id))
            for item in ranked:
                priority = item.evidence_breakdown.get("priority", {})
                cluster = item.evidence_breakdown.get("cluster") or {}
                if item.state == State.NOISE or priority.get("excluded_reason") or cluster.get("environmental_artifact"):
                    continue
                writer.writerow((item.event_id, item.cluster_id, item.state.value, repr(item.investigation_priority),
                                 " | ".join(priority.get("top_reasons", []))))

    atomic_write(path, write)
    return path


def explain_events(predictions: list[Prediction], manifest: DataFrame, config: ProjectConfig, *,
                   clusters: Sequence[ClusterRecord] | None = None, stub: bool = False) -> list[Prediction]:
    """Render the file-based stage and save the investigation queue."""
    if clusters is None:
        path = config.paths.outputs / "clusters.json"
        groups = json.loads(path.read_text(encoding="utf-8"))["clusters"] if path.is_file() else []
        clusters = [ClusterRecord.model_validate(group) for group in groups]
    items = explain_all(predictions, manifest, clusters=clusters, config=config, stub=stub)
    write_investigation_queue(items, config)
    return items
