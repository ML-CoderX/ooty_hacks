"""Render explanation templates with offsets for each displayed measurement."""

from __future__ import annotations

import re
from typing import Any

QUALITY_LABELS = {
    "audio_snr_db": "SNR", "audio_biological_fraction": "biological fraction",
    "image_blur": "blur score", "image_occlusion": "occlusion", "image_brightness": "brightness",
}
_MARKER = re.compile(r"\x00(\d+)\x00")


class Numbers:
    """Resolve dotted evidence keys and attach the exact spans of rendered numbers."""

    def __init__(self, evidence: dict[str, Any]) -> None:
        self.evidence = evidence
        self.tokens: list[tuple[str, int, str]] = []

    def show(self, field: str, precision: int = 2) -> str:
        """Stage a number formatted from the evidence dictionary."""
        value = self.evidence
        for key in field.split("."):
            value = value[key]
        formatted = f"{value:.{precision}f}"
        self.tokens.append((field, precision, formatted))
        return f"\x00{len(self.tokens) - 1}\x00"

    def finish(self, template: str) -> tuple[str, list[dict[str, Any]]]:
        """Substitute visible numbers and record their character ranges."""
        pieces, mentions = [], []
        end = offset = 0
        for match in _MARKER.finditer(template):
            raw = template[end:match.start()]
            field, precision, rendered = self.tokens[int(match.group(1))]
            pieces.extend((raw, rendered))
            offset += len(raw)
            mentions.append({"field": field, "start": offset, "end": offset + len(rendered),
                             "decimal_places": precision})
            offset += len(rendered)
            end = match.end()
        return "".join([*pieces, template[end:]]), mentions


def _window_interval(numbers: Numbers, field: str) -> str:
    return f"{numbers.show(field + '.start_s')}–{numbers.show(field + '.end_s')} s"


def _audio_details(numbers: Numbers, audio: dict | None) -> list[str]:
    if not audio:
        return []
    n = numbers.show
    best = audio["best_biological"]
    ignored = audio["noise_windows"]
    if not best and audio["best_noise"] and not audio["unclassified_windows"]:
        noise = audio["best_noise"]
        label = noise["label"]
        classification = (" classified as " + (label.removeprefix("noise:") if label != "__noise__" else "background noise")
                          if label else "")
        unit = "window" if ignored == 1 else "windows"
        return ["no biological windows detected",
                f"{n('audio.noise_windows', 0)} noise {unit}{classification}, strongest at "
                f"{_window_interval(numbers, 'audio.best_noise')} with noise score {n('audio.best_noise.score')}"]
    parts = [f"{n('audio.biological_windows', 0)} of {n('audio.window_count', 0)} windows biological"]
    if best:
        parts.append(f"best segment {_window_interval(numbers, 'audio.best_biological')}")
    if ignored:
        unit = "window" if ignored == 1 else "windows"
        parts.append(f"{n('audio.noise_windows', 0)} noise {unit} ignored")
    if audio["overlap_windows"]:
        unit = "window" if audio["overlap_windows"] == 1 else "windows"
        parts.append(f"overlap detected in {n('audio.overlap_windows', 0)} {unit}")
    return parts


def _image_details(numbers: Numbers, image: dict | None, driver: str | None) -> list[str]:
    if not image:
        return []
    n = numbers.show
    parts = []
    if image["animal_probability"] is not None:
        parts.append(f"animal probability {n('image.animal_probability')}")
    if image["tile_count"] and image["tile_label"]:
        parts.append(f"{n('image.agreeing_tiles', 0)} of {n('image.tile_count', 0)} scored tiles support "
                     f"{image['tile_label']}")
    elif image["tile_count"]:
        parts.append(f"{n('image.tile_count', 0)} scored tiles without a species label")
    for key in ("blur", "occlusion"):
        if image[key] is not None and driver != f"image_{key}":
            parts.append(f"{QUALITY_LABELS['image_' + key]} {n('image.' + key)}")
    return parts


def _media_sentence(numbers: Numbers, parts: dict) -> str:
    if not parts["modalities"]:
        return "No usable modalities contributed"
    clauses = []
    for name, modality in parts["modalities"].items():
        driver = modality["weight_driver"]
        evidence = (_audio_details(numbers, parts["audio"]) if name == "audio"
                    else _image_details(numbers, parts["image"], driver))
        suffix = ""
        if driver:
            measurement = numbers.show(f"modalities.{name}.quality_measurements.{driver}")
            unit = " dB" if driver == "audio_snr_db" else ""
            suffix = f", down-weighted for {QUALITY_LABELS[driver]} {measurement}{unit}"
        elif modality["weight"] < 0.40:
            suffix = ", with lower fusion weight"
        media = (name.title() if not clauses else name) + (" alone" if len(parts["modalities"]) == 1 else "")
        segment = f" ({', '.join(evidence)})" if evidence else ""
        clauses.append(f"{media} contributed at weight {numbers.show(f'modalities.{name}.weight')}{segment}{suffix}")
    return " and ".join(clauses)


def _gate_clause(numbers: Numbers, parts: dict) -> str:
    gate = parts["novelty"]["gate"]
    if gate is None or parts["outcome"]["human_confirmed"] or parts["outcome"]["state"] == "noise":
        return ""
    n = numbers.show
    relation = "above" if gate["score"] > gate["threshold"] else "at" if gate["score"] == gate["threshold"] else "below"
    if relation != "at" and round(gate["score"], 2) == round(gate["threshold"], 2):
        relation = "near"
    text = (f"{gate['modality'].title()} novelty {n('novelty.gate.score')} was {relation} the "
            f"{n('novelty.gate.threshold')} threshold for {gate['candidate_class']}")
    if gate["reason_code"] != "ok":
        text += f" ({gate['reason_code'].replace('_', ' ')})"
    if gate["knn_distance"] is not None and gate["reason_code"] != "ok":
        text += f", with kNN distance {n('novelty.gate.knn_distance')}"
    return text


def _conflict_clause(numbers: Numbers, conflict: dict) -> str:
    if not (detail := conflict["details"]):
        return "The recorded modality conflict was unresolved" if conflict["flagged"] else ""
    n = numbers.show
    resolution = {
        "ambiguous": "the conflict remained unresolved",
        "kept_with_penalty": "the pooled winner was kept with reduced confidence",
        "separate_subjects": "the claims were treated as separate subjects",
        "open_set_abstention": "open-set checks led to abstention",
    }[detail["resolution"]]
    return (f"Audio favored {detail['audio']['species']} ({n('conflict.details.audio.prob')}) and "
            f"image favored {detail['image']['species']} ({n('conflict.details.image.prob')}), "
            f"and {resolution} at pooled margin {n('conflict.details.posterior_margin')}")


def _ecology_clause(numbers: Numbers, ecology: dict) -> str:
    n = numbers.show
    driver = ecology["driver"]
    if not ecology["measured"]:
        return ""
    text = f"Ecological plausibility was {n('ecology.plausibility')}"
    if driver:
        description = {
            "habitat": lambda: f"habitat {ecology['context']['habitat']}",
            "altitude": lambda: f"altitude {n('ecology.context.altitude', 1)} m",
            "season": lambda: f"{ecology['context']['season']} season",
            "time": lambda: f"hour {n('ecology.context.time', 1)}",
        }[driver]()
        text += f" with {description} contributing {n(f'ecology.components.{driver}')}"
    if ecology["surprise"]:
        text += ", flagged as an ecological surprise"
    if ecology["synthetic"]:
        text += " using synthetic context"
    return text


def _cluster_clause(numbers: Numbers, cluster: dict | None) -> str:
    if cluster is None:
        return ""
    n = numbers.show
    text = f"The observation was assigned to cluster {n('cluster.cluster_id', 0)}"
    if cluster["size"] is not None:
        unit = "observation" if cluster["size"] == 1 else "observations"
        text += f" with {n('cluster.size', 0)} {unit}"
    if cluster["site_count"]:
        sites = cluster["sites"]
        site_names = ", ".join(sites[:3])
        text += (f" at {n('cluster.site_count', 0)} site" if cluster["site_count"] == 1
                 else f" across {n('cluster.site_count', 0)} sites")
        text += f" (including {site_names})" if len(sites) > 3 else f" ({site_names})"
    if cluster["environmental_artifact"]:
        text += ", flagged as an environmental artifact"
    return text


def _join(parts: list[str]) -> str:
    used = [part for part in parts if part]
    return " and ".join([used[0], *(part[:1].lower() + part[1:] for part in used[1:])]) if used else ""


def render_explanation(evidence: dict) -> tuple[str, list[dict[str, Any]]]:
    """Render two to four sentences and return evidence pointers for every measurement."""
    numbers = Numbers(evidence)
    outcome = evidence["outcome"]
    n = numbers.show
    if outcome["human_confirmed"]:
        head = f"Human-confirmed species {outcome['species']}"
    else:
        head = {
            "known": f"Known species {outcome['species']}",
            "novel": "Possible novel observation with no known species assigned",
            "noise": "Noise with no known species assigned",
            "ambiguous": "Ambiguous observation with no known species assigned",
        }[outcome["state"]]
    head += f" at {n('outcome.confidence')} confidence"
    if outcome["state"] == "novel":
        head += f" (fused novelty {n('novelty.score')})"
    if outcome["stub"]:
        head = f"Fixture prediction of {head[:1].lower()}{head[1:]}"
    sentences = [head, _media_sentence(numbers, evidence)]
    decision = _join([_conflict_clause(numbers, evidence["conflict"]), _gate_clause(numbers, evidence)])
    if decision:
        sentences.append(decision)
    context = [_ecology_clause(numbers, evidence["ecology"]), _cluster_clause(numbers, evidence["cluster"])]
    if outcome["state"] == "novel" and not evidence["priority"]["excluded_reason"]:
        context.append("It was queued for investigation" if any(context) else "The observation was queued for investigation")
    if context_sentence := _join(context):
        sentences.append(context_sentence)
    return numbers.finish(". ".join(sentences) + ".")
