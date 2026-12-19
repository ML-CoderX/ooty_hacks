"""Build the U1 pilot and publish only reviewable, attributed Adaption facts."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pandas as pd

from .adaption_stage import COLUMN_MAPPING, RECIPE, AdaptionStage, Job, Result
from .config import ProjectConfig
from .ingest.common import write_csv
from .logging_utils import get_logger
from .schema import atomic_write, save_json

LOG = get_logger(__name__)
TOPICS = ("visual_description", "habitat", "altitude_range", "active_season", "daily_activity_pattern", "call_description")
ECOLOGY = {"habitat", "altitude_range", "active_season", "daily_activity_pattern"}
FACT_COLUMNS = ("species", "field", "value", "source", "source_url", "verified", "weight", "dataset_id", "run_id")
SEED_COLUMNS = ("species", "field", "prompt", "completion", "source_url")
PRIOR_WEIGHT = 0.05
CONTROLS = {
    "hallucination_mitigation": True, "length": "concise",
    "blueprint": (
        "These are synthetic cross-dataset class identifiers, not synonyms for biological species. "
        "Answer only for the explicit source label in each question. Use corroborated public sources. "
        "Return only JSON with keys value and source_url. For altitude return an object with min_m and max_m. "
        "For other fields return a short string. Cite an HTTPS source supporting the answer. "
        "If the identifier or answer is uncertain, use null for both fields. Do not infer from the demo label."
    ),
}


def ensure_species_seed(config: ProjectConfig) -> Path:
    """Create an editable question grid with every answer and source blank."""
    destination = config.paths.data / "adaption" / "species_seed.csv"
    if destination.is_file():
        return destination
    mapping = pd.read_csv(config.paths.data / "species_map.csv", dtype=str, keep_default_na=False)
    questions = {
        "visual_description": "Which visible field marks distinguish the ENA24 camera label",
        "habitat": "Which habitats are documented for the BirdCLEF 2024 eBird code",
        "altitude_range": "What published elevation range in metres applies to the BirdCLEF 2024 eBird code",
        "active_season": "Which seasons are documented for acoustic activity of the BirdCLEF 2024 eBird code",
        "daily_activity_pattern": "Which times of day are documented for acoustic activity of the BirdCLEF 2024 eBird code",
        "call_description": "What published field marks describe the call of the BirdCLEF 2024 eBird code",
    }
    rows = []
    for field in TOPICS:
        for species in mapping.to_dict("records"):
            label = species["image_label" if field == "visual_description" else "audio_label"]
            key = f"[{species['demo_species']}:{field}]"
            prompt = f"{key} {questions[field]} {label!r}?"
            if field == "visual_description" and label == "bird":
                prompt += " This is a generic bird category. Abstain if species-specific marks cannot be established."
            rows.append({"species": species["demo_species"], "field": field, "prompt": prompt,
                         "completion": "", "source_url": ""})
    write_csv(destination, pd.DataFrame(rows, columns=SEED_COLUMNS))
    return destination


def _https(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = urlsplit(value)
        return parsed.scheme == "https" and bool(parsed.hostname) and not (parsed.username or parsed.password)
    except ValueError:
        return False


def load_species_seed(config: ProjectConfig) -> pd.DataFrame:
    """Read seed answers verbatim; require a source for any teammate-supplied answer."""
    path = ensure_species_seed(config)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not set(SEED_COLUMNS).issubset(frame) or frame.empty:
        raise ValueError("species_seed.csv is missing required seed data")
    if frame["prompt"].duplicated().any() or frame.duplicated(["species", "field"]).any():
        raise ValueError("species_seed.csv must have unique prompts and species/field pairs")
    if any(row["completion"].strip() and not _https(row["source_url"]) for row in frame.to_dict("records")):
        raise ValueError("Every supplied seed answer requires its HTTPS source")
    return frame.loc[:, list(SEED_COLUMNS)]


def _parse_value(field: str, value: Any) -> str | None:
    if field == "altitude_range":
        if not isinstance(value, dict) or set(value) != {"min_m", "max_m"}:
            return None
        start, end = value["min_m"], value["max_m"]
        if not all(isinstance(n, (int, float)) and not isinstance(n, bool) and math.isfinite(n) for n in (start, end)):
            return None
        return json.dumps(value, sort_keys=True) if -500 <= start <= end <= 9000 else None
    if isinstance(value, str):
        value = " ".join(value.split())
        if 0 < len(value) <= 600 and value.casefold() not in {"unknown", "null", "n/a", "not available"}:
            return value
    return None


def _facts(pilot: pd.DataFrame, result: Result) -> list[dict[str, Any]]:
    if not result.path or not result.job:
        return []
    known = {row["prompt"]: row for row in pilot.to_dict("records")}
    facts = {}
    frame = pd.read_parquet(result.path)
    for row in frame.to_dict("records"):
        original = row.get("original_prompt")
        prompt = original if isinstance(original, str) and original in known else row.get("prompt")
        completion = row.get("enhanced_completion")
        if not isinstance(prompt, str) or prompt not in known or not isinstance(completion, str):
            continue
        try:
            response = json.loads(completion)
        except (ValueError, TypeError):
            continue
        if not isinstance(response, dict) or not _https(response.get("source_url")):
            continue
        key = known[prompt]
        value = _parse_value(key["field"], response.get("value"))
        if not value:
            continue
        facts.setdefault((key["species"], key["field"]), {
            "species": key["species"], "field": key["field"], "value": value, "source": "adaption",
            "source_url": response["source_url"], "verified": False, "weight": PRIOR_WEIGHT,
            "dataset_id": result.job.dataset_id, "run_id": result.job.run_id,
        })
    return [value for _, value in sorted(facts.items())]


def publish_facts(config: ProjectConfig, pilot: pd.DataFrame, result: Result) -> None:
    """Publish the provider export, review queue and unverified low-weight priors."""
    if result.path is None or result.job is None:
        return
    root = config.paths.data
    destination = root / "adaption" / "species_knowledge_adapted.parquet"
    atomic_write(destination, lambda temp: shutil.copyfile(result.path, temp))
    facts = _facts(pilot, result)
    target = root / "habitat_table.csv"
    existing = pd.read_csv(target, dtype=str, keep_default_na=False) if target.is_file() else pd.DataFrame(
        columns=FACT_COLUMNS,
    )
    if not set(FACT_COLUMNS).issubset(existing):
        raise ValueError("habitat_table.csv must use the documented ecological fact columns")
    # Keep manual facts and any human-verified rows. Replace only machine-reviewed U1 priors.
    old = existing[(existing["source"] != "adaption") | (existing["verified"].str.casefold() == "true")]
    priors = [fact for fact in facts if fact["field"] in ECOLOGY]
    merged = pd.concat([old, pd.DataFrame(priors, columns=FACT_COLUMNS)], ignore_index=True)
    write_csv(target, merged)
    write_csv(config.paths.outputs / "adaption_review.csv", pd.DataFrame(facts, columns=FACT_COLUMNS))
    save_json(root / "adaption" / "species_facts.json", {
        "provider": "adaption", "fingerprint": result.job.fingerprint,
        "dataset_id": result.job.dataset_id, "run_id": result.job.run_id, "facts": facts,
    })
    for fact in priors:
        LOG.info("Unverified ecological fact %s / %s = %s (%s)",
                 fact["species"], fact["field"], fact["value"], fact["source_url"])
    LOG.info("Adaption supplied %s reviewable facts, including %s ecological priors", len(facts), len(priors))


def trusted_export_facts(config: ProjectConfig) -> list[dict[str, Any]]:
    """Read projected facts only when their genuine download receipt and checksum match."""
    root = config.paths.data / "adaption"
    try:
        facts = json.loads((root / "species_facts.json").read_text(encoding="utf-8"))
        fingerprint = facts["fingerprint"]
        if not isinstance(fingerprint, str) or len(fingerprint) != 64 or any(c not in "0123456789abcdef" for c in fingerprint):
            return []
        path = root / "cache" / fingerprint
        receipt = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        job = receipt["job"]
        export_hash = hashlib.sha256(path.with_suffix(".parquet").read_bytes()).hexdigest()
        if (facts["provider"] != "adaption" or receipt["provider"] != "adaption" or
                job["status"] != "succeeded" or job["dataset_id"] != facts["dataset_id"] or
                job["run_id"] != facts["run_id"] or not job["run_id"] or not job["dataset_id"] or
                export_hash != receipt["output_sha256"]):
            return []
        # Re-read the verified export so a change to the projected review JSON cannot alter prototypes.
        return _facts(load_species_seed(config), Result("cached", "reused", Job(**job), path.with_suffix(".parquet")))
    except (OSError, ValueError, KeyError, TypeError):
        return []


def run_species_knowledge(
    config: ProjectConfig, *, disabled: bool = False, estimate_only: bool = False,
) -> Result:
    """Process a deterministic U1 pilot or use a matching genuine cached export."""
    stage = AdaptionStage(config)
    if disabled or not config.adaption.enabled:
        return stage.skip("disabled")
    try:
        pilot = load_species_seed(config).head(config.adaption.pilot_rows)
        mapping = COLUMN_MAPPING if pilot["completion"].str.strip().ne("").any() else {"prompt": "prompt"}
        result = stage.execute(pilot, mapping, CONTROLS, RECIPE, "species-knowledge",
                               estimate_only=estimate_only)
        if not estimate_only and result.path:
            publish_facts(config, pilot, result)
        elif not estimate_only:
            review = config.paths.outputs / "adaption_review.csv"
            if not review.exists():
                write_csv(review, pd.DataFrame(columns=FACT_COLUMNS))
        return result
    except (OSError, ValueError, RuntimeError) as exc:
        LOG.warning("Adaption U1 unavailable (%s)", type(exc).__name__)
        return stage.skip("local_input_or_export_error")
    finally:
        stage.close()
