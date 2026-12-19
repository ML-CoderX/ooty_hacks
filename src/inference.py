"""Quality-adaptive fusion, conservative state decisions, and evidence."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from src.ecology import plausibility
from src.features import Cache, quality_weight, unit
from src.recognition import SpeciesHead, region_candidates
from src.schema import MODALITIES, ManifestRow, Prediction, State


def adaptive_fusion(
    qualities: dict[str, float], scores: dict[str, dict[str, float]],
    static: bool = False, coverage: dict[str, set[str]] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Weight usable modalities and combine evidence over species the models can score."""
    total = sum(1.0 if static else weight for weight in qualities.values())
    weights = {name: ((1.0 if static else qualities[name]) / total if name in qualities and total else 0.0)
               for name in MODALITIES}
    labels = set().union(*(value.keys() for value in scores.values()))
    fused = {}
    for label in sorted(labels):
        supporting = [name for name in qualities
                      if label in (coverage or {}).get(name, set(scores.get(name, {})))]
        denominator = sum(weights[name] for name in supporting)
        if denominator:
            fused[label] = sum(weights[name] * scores.get(name, {}).get(label, 0.0)
                               for name in supporting) / denominator
    return weights, fused


def predict_event(
    rows: list[ManifestRow], cache: Cache, heads: dict[str, dict[str, SpeciesHead]],
    profiles: dict[str, list[ManifestRow]], settings: dict[str, Any], *,
    static_fusion: bool = False, global_gate: bool = False,
) -> tuple[Prediction, dict[str, np.ndarray]]:
    """Interpret valid media and provide a vector per modality for novel events."""
    quality: dict[str, float | None] = dict.fromkeys(("audio_snr_db", "image_blur", "image_occlusion"))
    reliability = {}
    modality_scores: dict[str, dict[str, float]] = defaultdict(dict)
    vetted_scores: dict[str, dict[str, float]] = defaultdict(dict)
    novel_vectors: dict[str, list[np.ndarray]] = defaultdict(list)
    accepted: set[str] = set()
    audio_evidence, image_evidence = [], []
    rejected_ratios = []
    biological_scores = []
    conflicting = False
    unresolved = False
    for row in rows:
        features = cache.get(row)
        if features is None:
            continue
        modality = row["modality"]
        weight = quality_weight(modality, features.quality)
        if weight >= reliability.get(modality, 0):
            quality.update(features.quality)
            reliability[modality] = weight
        scores, passed, ratios = region_candidates(features.vectors, heads[modality], settings, global_gate)
        for index, (region, raw, candidates, ratio) in enumerate(zip(features.regions, scores, passed, ratios)):
            biological = region["biological"]
            biological_scores.append(biological)
            if biological < settings["biological_min"]:
                unresolved |= biological >= settings["biological_min"] * 0.75
                continue
            for label, prob in raw.items():
                modality_scores[modality][label] = max(prob, modality_scores[modality].get(label, 0))
            if weight < settings["quality_min"] and not static_fusion:
                unresolved = True
                continue
            rejected_ratios.append(ratio)
            ordered = sorted(candidates, key=lambda label: (-candidates[label], label))
            if modality == "image" and len(ordered) > 1:
                if candidates[ordered[0]] - candidates[ordered[1]] < settings["class_margin"]:
                    conflicting = True
                else:
                    ordered = ordered[:1]
            if not ordered:
                if ratio > 1 and any(head.threshold is not None for head in heads[modality].values()):
                    novel_vectors[modality].append(features.vectors[index])
                else:
                    unresolved = True
            labels = ordered or ["unidentified"]
            for label in labels:
                score = candidates.get(label, biological)
                if label != "unidentified":
                    accepted.add(label)
                    vetted_scores[modality][label] = max(score, vetted_scores[modality].get(label, 0))
                if modality == "audio":
                    audio_evidence.append({"start_s": region["start_s"], "end_s": region["end_s"],
                                           "label": label, "score": round(score, 6)})
                elif "xyxy" in region:
                    image_evidence.append({"record_id": row["id"], "xyxy": region["xyxy"],
                                           "label": label, "score": round(score, 6),
                                           "detector_score": round(biological, 6)})
    coverage = {name: set(models) for name, models in heads.items()}
    weights, fused_raw = adaptive_fusion(reliability, modality_scores, static_fusion, coverage)
    _, fused_vetted = adaptive_fusion(reliability, vetted_scores, static_fusion, coverage)
    max_biology = max(biological_scores, default=0.0)
    max_ratio = max(rejected_ratios, default=0.0)
    novelty = max_ratio / (1 + max_ratio)
    species = None
    state: State = "ambiguous"
    confidence = 0.0
    reason = "Insufficient usable evidence"
    if conflicting:
        reason = "Incompatible class candidates for the same image region"
        confidence = max(fused_vetted.values(), default=0.0)
    elif len(accepted) > 1:
        reason = "Multiple supported species: " + ", ".join(sorted(accepted))
        confidence = max(fused_vetted.values(), default=0.0)
    elif accepted and not novel_vectors and not unresolved:
        candidate = next(iter(accepted))
        confidence = fused_vetted.get(candidate, 0.0)
        if confidence >= settings["class_probability_min"]:
            species, state = candidate, "known"
            reason = "Biological signal passed its class-specific validation gate"
        else:
            reason = "Modalities provide insufficient combined support for one species"
    elif accepted:
        confidence = max(fused_vetted.values(), default=0.0)
        reason = "A known species and unresolved biological evidence are present"
    elif novel_vectors and not unresolved:
        state, confidence = "novel", min(max_biology, novelty)
        reason = "Biological signal falls outside calibrated class ranges"
    elif reliability and not unresolved and not novel_vectors and max_biology < settings["biological_min"]:
        if max(reliability.values()) >= settings["quality_min"]:
            state, confidence = "noise", 1 - max_biology
            reason = "No window or region reached the foreground threshold"
    eco, eco_reason = plausibility(species or (next(iter(accepted)) if len(accepted) == 1 else None), rows, profiles)
    missing = [f"{row['id']} ({cache.errors[row['id']]})" for row in rows if row["id"] in cache.errors]
    if missing:
        reason += ". Unusable media: " + ", ".join(missing)
    reason += f". {eco_reason}."
    if rows[0]["synthetic_pairing"]:
        reason += " Synthetic pairing."
    priority = 0.0 if state == "noise" else float(np.clip(
        0.50 * novelty + 0.20 * (state == "ambiguous") + 0.20 * conflicting +
        0.10 * (1 - eco), 0, 1,
    ))
    ranked = sorted(fused_raw.items(), key=lambda item: (-item[1], item[0]))[:5]
    result: Prediction = {
        "event_id": rows[0]["event_id"], "state": state, "species": species,
        "confidence": round(confidence, 6), "top_k": [{"species": label, "prob": round(prob, 6)} for label, prob in ranked],
        "novelty_score": round(novelty, 6), "cluster_id": -1,
        "modalities_used": [name for name in MODALITIES if name in reliability],
        "modality_weights": {name: round(value, 8) for name, value in weights.items()},
        "quality": {name: None if value is None else round(value, 6) for name, value in quality.items()},
        "eco_plausibility": round(eco, 6), "conflict": conflicting, "explanation": reason,
        "investigation_priority": round(priority, 6),
        "evidence": {"audio_segments": audio_evidence, "image_boxes": image_evidence},
    }
    vectors = {name: unit(np.mean(samples, axis=0)) for name, samples in novel_vectors.items()}
    return result, vectors if state == "novel" else {}
