"""Collect the non-performance evidence cited by the generated reviewer README."""

from __future__ import annotations

import csv
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
from typing import Any

from .explain import PRIORITY_WEIGHTS
from .evaluation_metrics import DROPOUT_PERCENTAGES, LEVELS, NOVELTY_FPR
from .schema import State

PACKAGES = ("numpy", "scikit-learn", "torch", "streamlit", "librosa", "open-clip-torch", "adaption")


def _load(path: Path, default: Any) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def _versions() -> dict[str, str]:
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    return packages


def collect_readme_evidence(inputs: Path, manifest: Path) -> dict:
    """Snapshot artifact facts without scoring or promoting anything."""
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else None
    audit = _load(inputs / "data_audit.json", {})
    audit_matches = digest is not None and audit.get("manifest_sha256") == digest
    audit_fields = ("dataset", "fixture", "manifest_rows", "duplicates_removed", "corrupt_files", "missing_values_total")
    summary = {key: audit[key] for key in audit_fields if key in audit} if audit_matches else {}
    missing = audit.get("missing_value_rates", {}) if audit_matches else {}
    summary["missing_value_rates"] = {key: value for key, value in sorted(missing.items()) if value}

    predictions = _load(inputs / "predictions.json", {})
    examples = {}
    for row in predictions.get("predictions", []):
        if row.get("state") in {state.value for state in State} and row.get("explanation") and row.get("evidence_breakdown"):
            examples.setdefault(row["state"], {"event_id": row["event_id"], "explanation": row["explanation"]})

    records = _load(inputs / "adaption_log.json", [])
    pilot = [record for record in records if record.get("stage") == "U1"]
    receipt = next((item for item in reversed(pilot) if item.get("run_id") and item.get("mode") in {"live", "cached"}), None)
    selected = receipt or next((item for item in reversed(pilot)
                                if item.get("status") not in {"stub_pipeline", "disabled"}), None)
    selected = selected or (pilot[-1] if pilot else {})
    fields = ("mode", "status", "dataset_id", "run_id", "input_rows", "output_rows", "quality_before", "quality_after")
    review = inputs / "adaption_review.csv"
    unresolved = []
    if review.is_file():
        with review.open(encoding="utf-8-sig", newline="") as handle:
            unresolved = sorted({row["field"] for row in csv.DictReader(handle)
                                 if row.get("field") and row.get("verified", "").strip().casefold() == "false"})
    return {
        "source_manifest_sha256": digest, "audit_matches_manifest": audit_matches,
        "audit": summary, "examples": examples, "examples_stub": bool(predictions.get("stub")),
        "adaption_run": {key: selected.get(key) for key in fields}, "unverified_fact_fields": unresolved,
        "priority_weights": PRIORITY_WEIGHTS.copy(), "reviewer_target_minutes": 10,
        "evaluation_protocol": {"dropout_percent": list(DROPOUT_PERCENTAGES), "fpr_percent": 100 * NOVELTY_FPR,
                                "degradation_levels": {kind: list(levels) for kind, levels in LEVELS.items()}},
        "environment": {"os": platform.system(), "architecture": platform.machine(), "cpu": platform.processor(),
                        "python": platform.python_version(), "packages": _versions()},
    }
