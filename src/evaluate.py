"""Compute and publish all evaluation metrics from manifest truth."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import adjusted_rand_score, average_precision_score, f1_score, roc_auc_score

from src.ecology import fit_profiles
from src.features import Cache
from src.inference import predict_event
from src.io import ROOT, config, key, read_json, write_json
from src.pipeline import RunPaths
from src.recognition import fit_heads
from src.schema import NOISE, ManifestRow, Prediction, group_events, read_manifest

LOG = logging.getLogger(__name__)


def reference(event: list[ManifestRow], known: set[str]) -> tuple[str, set[str]] | None:
    """Derive reference state from labeled media and the training taxonomy."""
    if any(row["label"] is None for row in event):
        return None
    animals = {row["label"] for row in event if row["label"] not in (None, NOISE)}
    if len(animals) > 1:
        return "ambiguous", animals
    if not animals:
        return "noise", animals
    return ("known" if animals <= known else "novel"), animals


def summarize_metrics(
    data: list[tuple[Prediction, str, set[str]]],
) -> dict[str, Any]:
    """Score reference events with explicit supports and nulls for inapplicable metrics."""
    expected = [state for _, state, _ in data]
    known = [(item, next(iter(labels))) for item, state, labels in data if state == "known"]
    unknown = [(item, next(iter(labels))) for item, state, labels in data if state == "novel"]
    background = [item for item, state, _ in data if state == "noise"]
    unknown_detection = [(item, state == "novel") for item, state, _ in data if state in {"known", "novel"}]
    y_unknown = [target for _, target in unknown_detection]
    scores = [item["novelty_score"] for item, _ in unknown_detection]
    evidence_hits = []
    for item, _, labels in data:
        if len(labels) < 2:
            continue
        detected = {evidence["label"] for items in item["evidence"].values() for evidence in items}
        evidence_hits.append(len(detected & labels) / len(labels))
    ranked = sorted(data, key=lambda case: (-case[0]["investigation_priority"], case[0]["event_id"]))
    budget = min(5, len(ranked))
    calibrated = [(item["confidence"], float(item["species"] == label)) for item, label in known
                  if item["state"] == "known"]
    assigned = [(item["cluster_id"], label) for item, label in unknown if item["cluster_id"] != -1]
    return {
        "events": len(data), "known_events": len(known), "unknown_events": len(unknown),
        "noise_events": len(background), "multi_species_events": len(evidence_hits),
        "state_macro_f1": float(f1_score(expected, [record["state"] for record, _, _ in data],
                                         labels=sorted(set(expected)), average="macro", zero_division=0)) if data else None,
        "known_species_macro_f1": float(f1_score(
            [label for _, label in known], [item["species"] or "__abstained__" for item, _ in known],
            labels=sorted({label for _, label in known}), average="macro", zero_division=0,
        )) if known else None,
        "known_coverage": float(np.mean([item["state"] == "known" for item, _ in known])) if known else None,
        "unknown_auroc": float(roc_auc_score(y_unknown, scores)) if len(set(y_unknown)) == 2 else None,
        "unknown_average_precision": float(average_precision_score(y_unknown, scores)) if len(set(y_unknown)) == 2 else None,
        "unknown_false_acceptance": float(np.mean([item["state"] == "known" for item, _ in unknown])) if unknown else None,
        "unknown_recall": float(np.mean([item["state"] == "novel" for item, _ in unknown])) if unknown else None,
        "noise_recall": float(np.mean([item["state"] == "noise" for item in background])) if background else None,
        "multiple_species_evidence_recall": float(np.mean(evidence_hits)) if evidence_hits else None,
        "overlap_localization_f1": None,
        "overlap_localization_reason": "The manifest provides labels but no reference time intervals or instance boxes.",
        "cluster_coverage": len(assigned) / len(unknown) if unknown else None,
        "cluster_adjusted_rand": float(adjusted_rand_score(
            [label for _, label in assigned], [cluster for cluster, _ in assigned],
        )) if len({label for _, label in assigned}) >= 2 else None,
        "accepted_known_brier": float(np.mean([(confidence - correct) ** 2
                                                for confidence, correct in calibrated])) if calibrated else None,
        "accepted_known_brier_support": len(calibrated),
        "investigation_yield_at_5": float(np.mean([state in {"novel", "ambiguous"} for _, state, _ in ranked[:budget]]))
        if budget else None,
    }


def evaluate(paths: RunPaths) -> dict[str, Any]:
    """Use immutable held-out labels, and test each ablation on the same frozen media."""
    rows = read_manifest(paths.manifest)
    predictions = read_json(paths.outputs / "predictions.json")
    by_event = {row["event_id"]: row for row in predictions}
    events = group_events(rows)
    if set(events) != set(by_event) or len(predictions) != len(by_event):
        raise ValueError("Predictions do not match the manifest. Rerun the pipeline.")
    settings = config(paths.config)
    cache = Cache(paths.cache, settings, offline=True, root=paths.root)
    heads = fit_heads(rows, cache, settings)
    known = {name for models in heads.values() for name in models}
    profiles = fit_profiles(rows)
    test = {event: group for event, group in events.items() if group[0]["split"] == "test"}
    primary = {event: group for event, group in test.items()
               if not group[0]["synthetic_pairing"] and "synthetic_audio_mix" not in group[0]["quality_flags"]}
    synthetic = {event: group for event, group in test.items() if event not in primary}
    production = lambda group: by_event[group[0]["event_id"]]

    def cases(
        subset: dict[str, list[ManifestRow]], predictor: Callable[[list[ManifestRow]], Prediction],
    ) -> list[tuple[Prediction, str, set[str]]]:
        result = []
        for group in subset.values():
            truth = reference(group, known)
            if truth is not None:
                result.append((predictor(group), *truth))
        return result

    def rerun(group: list[ManifestRow], **ablation: bool) -> Prediction:
        return predict_event(group, cache, heads, profiles, settings, **ablation)[0]

    paired = {event: group for event, group in test.items() if len({row["modality"] for row in group}) == 2}
    result = {
        "seed": settings["seed"], "split": "test", "prediction_fingerprint": key(predictions),
        "primary": summarize_metrics(cases(primary, production)),
        "synthetic_demonstration": summarize_metrics(cases(synthetic, production)),
        "by_modality": {name: summarize_metrics(cases({
            event: group for event, group in primary.items() if {row["modality"] for row in group} == {name}
        }, production)) for name in ("audio", "image")},
        "ablations": {
            "adaptive_gate": summarize_metrics(cases(primary, rerun)),
            "global_gate": summarize_metrics(cases(primary, lambda group: rerun(group, global_gate=True))),
            "adaptive_fusion_on_paired": summarize_metrics(cases(paired, rerun)),
            "equal_fusion_on_paired": summarize_metrics(cases(paired, lambda group: rerun(group, static_fusion=True))),
        },
        "missing_modality": {},
    }
    for name in ("audio", "image"):
        stripped = {event: [row for row in group if row["modality"] != name] for event, group in paired.items()}
        result["missing_modality"][f"without_{name}"] = summarize_metrics(cases(stripped, rerun))
    ledger_path = paths.outputs / "adaptation_log.json"
    if ledger_path.is_file():
        promoted = {entry["species"] for entry in read_json(ledger_path)}
        if promoted:
            after_promotion = []
            for event, group in primary.items():
                revised = reference(group, known | promoted)
                if revised is not None:
                    after_promotion.append((by_event[event], *revised))
            result["post_promotion"] = summarize_metrics(after_promotion)
    write_json(paths.outputs / "legacy_metrics.json", result)
    LOG.info("Wrote metrics for %s primary held-out events to %s", result["primary"]["events"], paths.outputs)
    return result


def legacy_main() -> None:
    """Evaluate a pipeline result against its corresponding manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.parquet")
    parser.add_argument("--cache", type=Path, default=ROOT / "cache" / "embeddings")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        evaluate(RunPaths(args.manifest, args.cache, args.outputs, args.config))
    except (ValueError, OSError) as exc:
        LOG.error("%s", exc)
        raise SystemExit(1) from exc


def main() -> None:
    """Forward the root module entry point to the grading evaluator by default."""
    if "--legacy" in sys.argv:
        sys.argv.remove("--legacy")
        legacy_main()
    else:
        raise SystemExit(subprocess.call([sys.executable, str(ROOT / "evaluate.py"), *sys.argv[1:]]))


if __name__ == "__main__":
    main()
