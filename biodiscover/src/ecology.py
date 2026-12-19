"""Soft ecological priors and event-level biodiversity summaries."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import pandas as pd

from .adaption_knowledge import PRIOR_WEIGHT, trusted_export_facts
from .config import ProjectConfig, get_config
from .schema import ManifestRow, Prediction, State, save_json, validate_manifest

HABITAT_COLUMNS = ("demo_species", "habitats", "altitude_min_m", "altitude_max_m", "active_seasons", "nocturnal", "notes")
ADJACENT = {
    frozenset(pair) for pair in (
        ("shola forest", "grassland"), ("shola forest", "riparian"), ("shola forest", "plantation"),
        ("grassland", "scrub"), ("grassland", "plantation"), ("plantation", "riparian"), ("plantation", "scrub"),
    )
}
ALIASES = {"woodland": "shola forest", "montane forest": "shola forest", "woodlands": "shola forest",
           "shola": "shola forest", "riparian forest": "riparian"}
MISSING = {"", "unknown", "not available", "n/a", "nan"}


def normalize_context(value: str | None) -> str | None:
    """Normalize metadata tokens and recognize missing-value placeholders."""
    token = " ".join(value.casefold().strip().split()) if value else ""
    return token if token not in MISSING else None


def habitat_name(value: str | None) -> str | None:
    """Map demo habitat synonyms to the Nilgiris template vocabulary."""
    token = normalize_context(value)
    return ALIASES.get(token, token)


@dataclass(frozen=True)
class HabitatProfile:
    """Editable habitat, altitude, season, and diel expectations."""

    habitats: frozenset[str]
    altitude_min: float | None
    altitude_max: float | None
    seasons: frozenset[str]
    nocturnal: bool | None


@dataclass(frozen=True)
class Plausibility:
    """The soft score, missing-context flags and individual channel scores."""

    score: float
    flags: tuple[str, ...]
    components: dict[str, float]
    measured: bool


def _tokens(value: str, normalizer=normalize_context) -> frozenset[str]:
    return frozenset(token for item in value.split("|") if (token := normalizer(item)) is not None)


def _finite(value: str) -> float | None:
    if not value.strip():
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Habitat table altitude must be finite")
    return number


def load_profiles(path: Path) -> dict[str, HabitatProfile]:
    """Read human-editable profiles, rejecting ambiguous or malformed rows."""
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if len(reader.fieldnames or ()) != len(HABITAT_COLUMNS) or set(reader.fieldnames or ()) != set(HABITAT_COLUMNS):
            raise ValueError(f"Invalid habitat table columns at {path}. Expected {', '.join(HABITAT_COLUMNS)}.")
        profiles = {}
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Invalid habitat profile on line {reader.line_num} of {path}")
            label = normalize_context(row["demo_species"])
            lower, upper = (_finite(row[key]) for key in ("altitude_min_m", "altitude_max_m"))
            diel = row["nocturnal"].strip()
            if (not label or label in profiles or diel not in ("", "0", "1")
                    or (lower is not None and upper is not None and lower > upper)):
                raise ValueError(f"Invalid habitat profile on line {reader.line_num} of {path}")
            profiles[label] = HabitatProfile(
                _tokens(row["habitats"], habitat_name), lower, upper, _tokens(row["active_seasons"]),
                None if not diel else diel == "1",
            )
        return profiles


def assess_plausibility(species: str | None, habitat: str | None, altitude_m: float | None,
                        season: str | None, hour_of_day: float | None, *, config: ProjectConfig,
                        profiles: Mapping[str, HabitatProfile]) -> Plausibility:
    """Score available dimensions, excluding missing values from the aggregate."""
    habitat, season = habitat_name(habitat), normalize_context(season)
    altitude_m = altitude_m if altitude_m is not None and math.isfinite(altitude_m) else None
    hour_of_day = hour_of_day if hour_of_day is not None and 0 <= hour_of_day < 24 else None
    fields = {"habitat": habitat, "altitude": altitude_m, "season": season, "time": hour_of_day}
    flags = [f"missing_{key}" for key, value in fields.items() if value is None]
    profile = profiles.get(normalize_context(species))
    components = {}
    if profile is None:
        flags.append("unknown_species_profile")
    else:
        if habitat and profile.habitats:
            components["habitat"] = (
                1.0 if habitat in profile.habitats else
                0.4 if any(frozenset((habitat, expected)) in ADJACENT for expected in profile.habitats) else 0.1
            )
        if altitude_m is not None and (profile.altitude_min is not None or profile.altitude_max is not None):
            lower = profile.altitude_min if profile.altitude_min is not None else altitude_m
            upper = profile.altitude_max if profile.altitude_max is not None else altitude_m
            distance = max(0.0, lower - altitude_m, altitude_m - upper)
            components["altitude"] = math.exp(-0.5 * (distance / config.ecology.altitude_scale_m) ** 2)
        if season and profile.seasons:
            components["season"] = 1.0 if season in profile.seasons else 0.25
        if hour_of_day is not None and profile.nocturnal is not None:
            night = hour_of_day < 6 or hour_of_day >= 18
            twilight = 5 <= hour_of_day < 7 or 17 <= hour_of_day < 19
            components["time"] = 0.65 if twilight else 1.0 if night == profile.nocturnal else 0.2
        flags.extend(f"unknown_{key}_preference" for key, value in fields.items()
                     if value is not None and key not in components)
    return Plausibility(mean(components.values()) if components else 0.5, tuple(flags),
                        {key: components.get(key, 0.5) for key in fields}, bool(components))


def plausibility(species: str | None, habitat: str | None, altitude_m: float | None, season: str | None,
                 hour_of_day: float | None, *, config: ProjectConfig | None = None) -> float:
    """Return the configured scalar plausibility for a species and observation."""
    config = config or get_config()
    profiles = load_profiles(config.paths.data / "habitat_table.csv")
    return assess_plausibility(species, habitat, altitude_m, season, hour_of_day,
                               config=config, profiles=profiles).score


@dataclass(frozen=True)
class Context:
    """Consistent metadata shared by the records of an event."""

    site: str | None
    habitat: str | None
    altitude: float | None
    season: str | None
    hour: float | None
    synthetic: bool


def event_context(rows: Sequence[ManifestRow]) -> Context:
    """Use consistent metadata and estimate local solar time when longitude is known."""
    def unique(field: str, normalizer=lambda value: value):
        values = {normalizer(getattr(row, field)) for row in rows} - {None}
        return next(iter(values)) if len(values) == 1 else None

    stamp = unique("timestamp")
    longitude = unique("lon")
    hour = None
    if stamp is not None:
        if stamp.tzinfo is not None and longitude is not None:
            # Longitude gives a local solar hour where a civil timezone is unavailable.
            utc = pd.Timestamp(stamp).tz_convert("UTC")
            hour = (utc.hour + utc.minute / 60 + longitude / 15) % 24
        else:
            hour = stamp.hour + stamp.minute / 60
    return Context(unique("site_id"), unique("habitat", habitat_name), unique("altitude_m"),
                   unique("season", normalize_context), hour, any(row.synthetic_pairing for row in rows))


def _adaption_support(species: str, context: Context, facts: Sequence[dict[str, Any]]) -> bool:
    for fact in facts:
        if fact["species"] != species or fact["verified"] is not False:
            continue
        if fact["field"] == "habitat" and context.habitat and context.habitat in fact["value"].casefold():
            return True
        if fact["field"] == "active_season" and context.season and context.season in fact["value"].casefold():
            return True
        if fact["field"] == "altitude_range" and context.altitude is not None:
            altitude = json.loads(fact["value"])
            if altitude["min_m"] <= context.altitude <= altitude["max_m"]:
                return True
    return False


@dataclass(frozen=True)
class EcologyPrior:
    """Reusable profile table and optionally verified-receipt Adaption facts."""

    config: ProjectConfig
    profiles: Mapping[str, HabitatProfile]
    facts: Sequence[dict[str, Any]] = ()

    @classmethod
    def load(cls, config: ProjectConfig) -> EcologyPrior:
        """Load the manual profile table and source-backed Adaption suggestions."""
        facts = trusted_export_facts(config) if config.adaption.enabled else []
        return cls(config, load_profiles(config.paths.data / "habitat_table.csv"), facts)

    def assess(self, species: str | None, context: Context) -> Plausibility:
        """Score context and cap any unverified Adaption boost at five percent."""
        result = assess_plausibility(species, context.habitat, context.altitude, context.season, context.hour,
                                     config=self.config, profiles=self.profiles)
        flags = (*result.flags, "synthetic_ecological_context") if context.synthetic else result.flags
        score = result.score
        if species and not context.synthetic and _adaption_support(species, context, self.facts):
            score = (1 - PRIOR_WEIGHT) * score + PRIOR_WEIGHT
            flags = (*flags, "adaption_support_unverified")
        return Plausibility(score, flags, result.components, result.measured)

    def posterior(self, probabilities: Mapping[str, float], context: Context) -> tuple[dict[str, float], dict[str, Plausibility]]:
        """Reweight probabilities by the bounded, temperature-controlled prior."""
        settings = self.config.ecology
        scores = {label: self.assess(label, context) for label in probabilities}
        if settings.alpha == 0 or len({item.score for item in scores.values()}) <= 1:
            return dict(probabilities), scores
        weights = {label: probability * (settings.floor + (1 - settings.floor) * scores[label].score) ** settings.alpha
                   for label, probability in probabilities.items()}
        total = sum(weights.values())
        return ({label: value / total for label, value in weights.items()} if total else {}, scores)


def ecological_plausibility(
    species: str | None, event: Sequence[ManifestRow], references: Sequence[ManifestRow],
    *, config: ProjectConfig | None = None,
) -> float:
    """Return the event's profile-based score for existing ecology callers."""
    return EcologyPrior.load(config or get_config()).assess(species, event_context(event)).score


def diversity_report(predictions: Sequence[Prediction], manifest: pd.DataFrame | None = None, *,
                     config: ProjectConfig | None = None, fixture: bool | None = None) -> dict[str, Any]:
    """Write observed species counts and site-incidence co-occurrence without extrapolation."""
    config = config or get_config()
    frame = pd.read_parquet(config.paths.manifest) if manifest is None else manifest
    rows = validate_manifest(frame)
    by_event = defaultdict(list)
    for row in rows:
        by_event[row.event_id].append(row)
    sites, habitats, joint = defaultdict(list), defaultdict(list), defaultdict(list)
    unusual = []
    prior = EcologyPrior.load(config)
    seen = set()
    for prediction in predictions:
        if prediction.event_id in seen:
            raise ValueError(f"Repeated event in diversity report: {prediction.event_id}")
        if prediction.event_id not in by_event:
            raise ValueError(f"Event absent from manifest: {prediction.event_id}")
        seen.add(prediction.event_id)
        context = event_context(by_event[prediction.event_id])
        site, habitat = context.site or "unknown", context.habitat or "unknown"
        sites[site].append(prediction)
        habitats[habitat].append(prediction)
        joint[site, habitat].append(prediction)
        if prediction.species and context.habitat:
            assessment = prior.assess(prediction.species, context)
            habitat_score = assessment.components["habitat"]
            if habitat_score < 0.5:
                unusual.append({"event_id": prediction.event_id, "species": prediction.species, "site_id": context.site,
                                "habitat": habitat, "habitat_score": habitat_score, "eco_surprise": prediction.eco_surprise,
                                "synthetic_pairing": context.synthetic})

    def summarize(group: Sequence[Prediction]) -> dict[str, Any]:
        species = Counter(item.species for item in group if item.state == State.KNOWN and item.species)
        total = sum(species.values())
        proportions = [n / total for n in species.values()]
        states = {state.value: sum(item.state == state for item in group) for state in State}
        return {"events": len(group), "richness": len(species), "shannon": -sum(p * math.log(p) for p in proportions) or 0.0,
                "species_counts": dict(sorted(species.items())), "state_counts": states,
                "novelty_rate": states["novel"] / len(group)}

    per_site = {key: summarize(group) for key, group in sorted(sites.items())}
    labels = sorted({label for group in per_site.values() for label in group["species_counts"]})
    incidence = [set(group["species_counts"]) for key, group in per_site.items() if key != "unknown"]
    matrix = [[sum(a in site and b in site for site in incidence) for b in labels] for a in labels]
    high = [{"site_id": site, "events": group["events"], "novelty_rate": group["novelty_rate"]}
            for site, group in per_site.items() if site != "unknown" and
            group["events"] >= config.ecology.min_site_observations and
            group["novelty_rate"] >= config.ecology.novelty_rate_threshold]
    report = {"fixture": (all(row.source_dataset.startswith(("fixture:", "stub_")) for row in rows)
                          if fixture is None else fixture),
              "synthetic_pairing": any(row.synthetic_pairing for row in rows), "events": len(seen), "by_site": per_site,
              "by_habitat": {key: summarize(group) for key, group in sorted(habitats.items())},
              "by_site_habitat": [{"site_id": key[0], "habitat": key[1], **summarize(group)}
                                  for key, group in sorted(joint.items())],
              "cooccurrence": {"unit": "site", "species": labels, "matrix": matrix},
              "unusual_patterns": {"outside_expected_habitat": unusual, "high_novelty_sites": high}}
    save_json(config.paths.outputs / "diversity_report.json", report)
    return report
