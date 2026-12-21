"""Assemble manifest observations into adaptive, ecology-aware event decisions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from statistics import mean

import pandas as pd

from .config import ProjectConfig
from .ecology import EcologyPrior, event_context
from .fusion import MODALITIES, Fused, ModalitySignal, Reliability, combine_modalities, modality_weights, quality_features, ranked
from .fusion_inputs import AUDIO_FEATURES, IMAGE_FEATURES, Observation
from .schema import Evidence, ExplanationInputs, ImageFrameEvidence, ManifestRow, Modality, NoveltyEvidence, Prediction, Quality, State, validate_manifest


@dataclass(frozen=True)
class Event:
    """One event's media roster and grouped evidence."""

    rows: list[ManifestRow]
    signals: dict[Modality, ModalitySignal]
    quality: Quality
    evidence: dict[Modality, Evidence]
    novelty_gates: list[NoveltyEvidence] = field(default_factory=list)
    image_animal_probability: float | None = None
    image_frames: list[ImageFrameEvidence] = field(default_factory=list)


def group_events(manifest: pd.DataFrame, observations: Sequence[Observation]) -> dict[str, Event]:
    """Aggregate within-modality media, keeping one decision for each manifest event."""
    by_event = defaultdict(list)
    for row in validate_manifest(manifest):
        by_event[row.event_id].append(row)
    by_media = {obs.row.id: obs for obs in observations}
    events = {}
    for event, rows in by_event.items():
        signals, quality, evidence = {}, {}, {}
        gates, animal_probabilities, image_frames = [], [], []
        for modality, features in (("audio", AUDIO_FEATURES), ("image", IMAGE_FEATURES)):
            used = [by_media[row.id] for row in rows if row.modality == modality and row.id in by_media]
            image_frames.extend(obs.image_frame for obs in used if obs.image_frame is not None)
            active = [obs for obs in used if obs.signal.state != State.NOISE and obs.signal.probabilities]
            gates.extend(obs.novelty_gate for obs in (active or used) if obs.novelty_gate is not None)
            animal_probabilities.extend(obs.image_animal_probability for obs in (active or used)
                                        if obs.image_animal_probability is not None)
            for feature in features:
                values = [getattr(obs.quality, feature) for obs in (active or used)
                          if getattr(obs.quality, feature) is not None]
                quality[feature] = mean(values) if values else None
            if active:
                labels = {label for obs in active for label in obs.signal.probabilities}
                combined = {label: mean(obs.signal.probabilities.get(label, 0) for obs in active)
                            for label in sorted(labels)}
                states = {obs.signal.state for obs in active}
                state = (State.NOVEL if State.NOVEL in states else State.KNOWN if State.KNOWN in states
                         else State.AMBIGUOUS)
                signals[modality] = ModalitySignal(combined, max(obs.signal.novelty for obs in active), state)
            elif any(obs.signal.state == State.NOISE for obs in used):
                signals[modality] = ModalitySignal({}, state=State.NOISE)
            evidence[modality] = Evidence(
                audio_segments=[item for obs in active or used for item in obs.evidence.audio_segments],
                image_boxes=[item for obs in active or used for item in obs.evidence.image_boxes],
            )
        events[event] = Event(rows, signals, Quality(**quality), evidence, gates,
                              mean(animal_probabilities) if animal_probabilities else None, image_frames)
    return events


def event_prediction(event_id: str, event: Event, reliability: Reliability, prior: EcologyPrior,
                     config: ProjectConfig) -> Prediction:
    """Resolve gated evidence and keep an auditable pre-prior and final posterior."""
    fused = combine_modalities(event.signals, event.quality, config, reliability)
    context = event_context(event.rows)
    final, scores = prior.posterior(fused.probabilities, context)
    fused_top, final_top = ranked(fused.probabilities), ranked(final)
    state, species, reason = _decision(event.signals, fused, final, config)
    used = fused.modalities
    weights = fused.weights
    if state == State.NOISE:
        used = [name for name in MODALITIES if name in event.signals]
        weights = modality_weights({name: reliability.predict(name, event.quality, config) for name in used})
    assessment = scores[species] if species is not None else prior.assess(None, context)
    confidence = final[species] if species is not None else final_top[0].prob if final_top else float(state == State.NOISE)
    details = fused.details
    if details is not None and details.resolution == "kept_with_penalty":
        if state == State.KNOWN:
            confidence *= 1 - config.fusion.conflict_penalty
        else:
            details = details.model_copy(update={"resolution": "open_set_abstention"})
    flags = list(assessment.flags)
    if species and final_top[0].species != species:
        flags.append("ecological_prior_disagreed_with_conflict_winner")
    surprise = bool(species and assessment.measured and confidence >= config.thresholds.known_probability
                    and assessment.score < config.ecology.surprise_thresh)
    priority = max(fused.novelty, confidence if surprise else 0)
    if details:
        reason += (f" Audio favored {details.audio.species} ({details.audio.prob:.2f}) and image favored "
                   f"{details.image.species} ({details.image.prob:.2f}). Pooled margin {details.posterior_margin:.2f}.")
    return Prediction(
        event_id=event_id, state=state, species=species, confidence=confidence, top_k=final_top,
        top_k_fused=fused_top, top_k_final=final_top, novelty_score=fused.novelty, cluster_id=-1,
        modalities_used=used, modality_weights=weights, quality=event.quality, eco_plausibility=assessment.score,
        ecology_flags=flags, eco_surprise=surprise, conflict=fused.conflict, conflict_details=details,
        explanation=reason, investigation_priority=priority,
        explanation_inputs=ExplanationInputs(
            novelty_gates=[gate for gate in event.novelty_gates if gate.modality in used],
            image_animal_probability=event.image_animal_probability if "image" in used else None,
            image_frames=event.image_frames,
            ecology_components={key: value for key, value in assessment.components.items()
                                if assessment.measured and f"missing_{key}" not in assessment.flags
                                and f"unknown_{key}_preference" not in assessment.flags},
            weight_drivers=_weight_drivers(event.quality, weights, used, reliability, config),
        ),
        evidence=Evidence(audio_segments=event.evidence["audio"].audio_segments if "audio" in used else [],
                          image_boxes=event.evidence["image"].image_boxes if "image" in used else []),
    )


def _weight_drivers(quality, weights, used, reliability: Reliability, config: ProjectConfig) -> dict:
    drivers = {}
    for modality, features in (("audio", AUDIO_FEATURES), ("image", IMAGE_FEATURES)):
        if modality not in used or getattr(weights, modality) >= 0.40:
            continue
        coefficients = reliability.coefficients.get(modality)
        if coefficients is None and config.fusion.fallback_quality_weight == 0:
            continue
        scaled = quality_features(modality, quality)
        contributions = [(scaled[i] - 0.5) * (coefficients[i + 1] if coefficients else 1) for i in range(len(features))]
        available = [(value, key) for value, key in zip(contributions, features)
                     if value < 0 and getattr(quality, key) is not None]
        if available:
            drivers[modality] = min(available)[1]
    return drivers


def _decision(signals: Mapping[Modality, ModalitySignal], fused: Fused, final: Mapping[str, float], config: ProjectConfig
              ) -> tuple[State, str | None, str]:
    if not final:
        if signals and all(signal.state == State.NOISE for signal in signals.values()):
            return State.NOISE, None, "Available media were flagged as noise."
        return State.AMBIGUOUS, None, "No usable species scores."
    if fused.details and fused.details.resolution in ("ambiguous", "separate_subjects"):
        reason = ("Both modalities support different subjects." if not fused.conflict else
                  "Confident modality claims disagree and the pooled margin is small.")
        return State.AMBIGUOUS, None, reason
    novel = [name for name in fused.modalities if signals[name].state == State.NOVEL]
    if any(fused.novelty_support[name] >= config.fusion.novelty_veto_relative_reliability for name in novel):
        return State.NOVEL, None, "A reliable modality exceeded its calibrated novelty threshold."
    if novel:
        return State.AMBIGUOUS, None, "A lower-reliability modality raised a novelty concern."
    winner = ranked(fused.probabilities if fused.conflict else final, 1)[0].species
    supported = {ranked(signals[name].probabilities, 1)[0].species for name in fused.modalities
                 if signals[name].state == State.KNOWN}
    if winner not in supported:
        return State.AMBIGUOUS, None, "The proposed species lacked a known decision from either open-set gate."
    if final[winner] < config.thresholds.known_probability:
        return State.AMBIGUOUS, None, "The species posterior is below the configured acceptance minimum."
    reason = ("Kept the pooled winner with a confidence penalty." if fused.conflict else
              "Known species supported by the open-set gate and adaptive fusion.")
    return State.KNOWN, winner, reason
