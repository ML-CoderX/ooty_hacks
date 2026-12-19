"""Create explicitly synthetic demo events and assign leakage-aware event splits."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Any

import pandas as pd

from ..schema import is_noise_label, validate_manifest
from .common import label_text, manifest_frame, stable_id

SYNTHETIC_SITES = {
    "woodland": (850, "post-monsoon"),
    "grassland": (1050, "pre-monsoon"),
    "scrub": (650, "winter"),
    "riparian": (480, "monsoon"),
    "montane forest": (1650, "monsoon"),
}
SPLIT_NAMES = ("train", "val", "test")
UNUSABLE = {"missing_file", "corrupt_media", "near_duplicate_secondary"}


@dataclass(frozen=True)
class SpeciesMapping:
    """A synthetic namespace linking one source audio class and one image class."""

    demo_species: str
    audio_label: str
    image_label: str
    taxon_group: str
    habitat_hint: str


def load_species_map(path: Path) -> list[SpeciesMapping]:
    """Read one-to-one source mappings so held-out classes cannot leak via aliases."""
    frame = pd.read_csv(path, dtype=str)
    fields = list(SpeciesMapping.__annotations__)
    if not set(fields).issubset(frame) or frame.empty:
        raise ValueError(f"{path} requires a nonempty mapping with columns {fields}")
    mapped = []
    for item in frame[fields].to_dict("records"):
        names = [label_text(item[field]) for field in fields]
        if None in names:
            raise ValueError(f"Missing field in species map row {item}")
        mapping = SpeciesMapping(*names)
        if mapping.habitat_hint not in SYNTHETIC_SITES:
            raise ValueError(f"Unknown synthetic habitat {mapping.habitat_hint!r}")
        mapped.append(mapping)
    for field in ("demo_species", "audio_label", "image_label"):
        if len({getattr(item, field) for item in mapped}) != len(mapped):
            raise ValueError(f"{field} must be unique in the species map")
    return mapped


def _row_dicts(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [item.model_dump() for item in validate_manifest(frame)]


def _take_pairs(audio: list[dict], images: list[dict], ratio: float) -> list[list[dict]]:
    smaller = min(len(audio), len(images))
    shared = min(smaller, max(1, round(smaller * ratio))) if smaller else 0
    paired = [[left, right] for left, right in zip(audio[:shared], images[:shared])]
    return [*paired, *[[row] for row in audio[shared:]], *[[row] for row in images[shared:]]]


def _assign_event(
    group: list[dict], prefix: str, habitat: str | None = None, mapping: SpeciesMapping | None = None,
) -> None:
    event = prefix + "-" + stable_id(*(row["id"] for row in group))
    for row in group:
        row["event_id"] = event
        row["synthetic_pairing"] = mapping is not None or len(group) > 1
        if mapping is not None:
            row["quality_flags"].append(f"source_label:{row['label']}")
            if mapping.taxon_group == "mixed":
                row["quality_flags"].append("cross_taxon_demo_mapping")
            row["label"] = mapping.demo_species
        if habitat:
            altitude, season = SYNTHETIC_SITES[habitat]
            row.update(site_id=f"demo-{habitat.replace(' ', '-')}", habitat=habitat,
                       altitude_m=altitude, season=season, lat=None, lon=None, timestamp=None)
            row["quality_flags"].append("synthetic_site_metadata")


def _split_targets(count: int) -> dict[str, int]:
    fractions = (0.6, 0.2, 0.2)
    quotas = [count * fraction for fraction in fractions]
    targets = [math.floor(quota) for quota in quotas]
    for index in sorted(range(3), key=lambda i: (-(quotas[i] - targets[i]), i))[:count - sum(targets)]:
        targets[index] += 1
    if count >= 3:
        for i, target in enumerate(targets):
            if target == 0:
                donor = max(range(3), key=targets.__getitem__)
                targets[donor] -= 1
                targets[i] += 1
    return dict(zip(SPLIT_NAMES, targets))


def assign_splits(rows: list[dict[str, Any]], seed: int, holdouts: set[str]) -> None:
    """Stratify by event and keep shared camera bursts and ESC takes together."""
    events: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["split"] != "unlabeled":
            events[row["event_id"]].append(row)
    parents = {event: event for event in events}

    def root(event: str) -> str:
        while parents[event] != event:
            parents[event] = parents[parents[event]]
            event = parents[event]
        return event

    links: dict[str, str] = {}
    strata = {}
    for event, group in events.items():
        labels = sorted({row["label"] for row in group if row["label"] and not is_noise_label(row["label"])})
        strata[event] = "|".join(labels) if labels else "__noise__"
        for row in group:
            for flag in row["quality_flags"]:
                if flag.startswith(("camera_sequence:", "esc50_source_clip:")):
                    first = links.setdefault(flag, event)
                    parents[root(event)] = root(first)
    components: dict[str, list[str]] = defaultdict(list)
    for event in sorted(events):
        components[root(event)].append(event)
    total = Counter(strata.values())
    budgets = {label: _split_targets(size) for label, size in total.items()}
    rng = Random(seed)
    blocks = list(components.values())
    rng.shuffle(blocks)
    blocks.sort(key=len, reverse=True)
    assigned = {name: Counter() for name in SPLIT_NAMES}
    # Reserve test events before allocating the train/val/test budget.
    blocks.sort(key=lambda block: not any(row["label"] in holdouts for event in block for row in events[event]))
    for block in blocks:
        labels = Counter(strata[event] for event in block)
        forced = any(row["label"] in holdouts for event in block for row in events[event])
        split = "test" if forced else max(SPLIT_NAMES, key=lambda name: sum(
            amount * (budgets[label][name] - assigned[name][label]) for label, amount in labels.items()
        ))
        assigned[split].update(labels)
        for event in block:
            for row in events[event]:
                row["split"] = split


def build_demo_events(
    frame: pd.DataFrame, mappings: list[SpeciesMapping], seed: int, holdout_species: list[str] | None = None,
    holdout_count: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Pair independent source records once and reserve entire synthetic classes for test."""
    rows = _row_dicts(frame)
    rng = Random(seed)
    pools: dict[tuple[str, str], list[dict]] = defaultdict(list)
    noise: dict[str, list[dict]] = defaultdict(list)
    singles = []
    for row in sorted(rows, key=lambda candidate: candidate["id"]):
        if row["split"] == "unlabeled" or row["label"] is None or UNUSABLE.intersection(row["quality_flags"]):
            row["split"] = "unlabeled"
            singles.append(row)
        elif is_noise_label(row["label"]):
            noise[row["modality"]].append(row)
        else:
            pools[(row["modality"], row["label"])].append(row)
    for group in [*pools.values(), *noise.values()]:
        rng.shuffle(group)
    active = set()
    result = []
    for mapping in mappings:
        audio = pools.pop(("audio", mapping.audio_label), [])
        images = pools.pop(("image", mapping.image_label), [])
        if audio or images:
            active.add(mapping.demo_species)
        if audio and images:
            # Limit the larger pool so the labeled demo coverage stays close to the target.
            sample_size = min(len(audio), len(images))
            for row in [*audio[sample_size:], *images[sample_size:]]:
                row["quality_flags"].append("demo_pairing_surplus")
                row["split"] = "unlabeled"
                singles.append(row)
            audio, images = audio[:sample_size], images[:sample_size]
        # 70 paired and 30 singles correspond to 70 of 85 recordings in each balanced modality.
        for event in _take_pairs(audio, images, 70 / 85):
            _assign_event(event, "demo", mapping.habitat_hint, mapping)
            result.extend(event)
    holdouts = {label_text(value) for value in holdout_species or []}
    unavailable = holdouts - active
    if unavailable:
        raise ValueError(f"Holdout species have no usable mapped media: {sorted(str(name) for name in unavailable)}")
    if holdout_count:
        candidates = sorted(active - holdouts)
        if holdout_count < 0 or holdout_count >= len(candidates):
            raise ValueError("Holdout count must leave at least one eligible demo species")
        holdouts.update(rng.sample(candidates, holdout_count))
    for event in _take_pairs(noise["audio"], noise["image"], 1):
        _assign_event(event, "background", "woodland" if len(event) > 1 else None)
        result.extend(event)
    for group in pools.values():
        for row in group:
            row["quality_flags"].append("unmapped_demo_label")
            row["split"] = "unlabeled"
            singles.append(row)
    for row in singles:
        if row["label"] is not None:
            row["quality_flags"].append(f"source_label:{row['label']}")
            row["label"] = None
        _assign_event([row], "unlabeled")
        result.append(row)
    assign_splits(result, seed, holdouts)
    output = manifest_frame(sorted(result, key=lambda row: (row["event_id"], row["id"])))
    validate_manifest(output)
    return output, {
        "species": sorted(holdouts), "seed": seed,
        "test_events": sorted({row["event_id"] for row in result if row["label"] in holdouts}),
        "missing_mapped_species": sorted({item.demo_species for item in mappings} - active),
        "pairing_surplus_rows": sum("demo_pairing_surplus" in row["quality_flags"] for row in singles),
    }


def summarize_events(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize event-level splits, available modalities and per-species support."""
    splits: Counter = Counter()
    coverage: dict[str, Counter] = {"all": Counter(), "demo_species": Counter()}
    classes: dict[str, Counter] = defaultdict(Counter)
    for _, group in frame.groupby("event_id", sort=True):
        split = group.iloc[0]["split"]
        splits[split] += 1
        modalities = set(group["modality"])
        category = "paired" if modalities == {"audio", "image"} else next(iter(modalities)) + "_only"
        coverage["all"][category] += 1
        labels = {value for value in group["label"].dropna() if not is_noise_label(value)}
        if split != "unlabeled" and labels:
            coverage["demo_species"][category] += 1
            for label in labels:
                classes[label][split] += 1
    return {
        "events_per_split": {name: splits[name] for name in (*SPLIT_NAMES, "unlabeled")},
        "modality_coverage": {key: {name: counts[name] for name in ("paired", "audio_only", "image_only")}
                              for key, counts in coverage.items()},
        "per_species": {label: {name: count[name] for name in SPLIT_NAMES} for label, count in sorted(classes.items())},
    }
