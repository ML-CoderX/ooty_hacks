"""Run manifest-driven recognition, discovery, and Adaption evidence review."""

from __future__ import annotations

import argparse
import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from filelock import FileLock

from src.adaption_stage import review
from src.discovery import discover
from src.ecology import fit_profiles
from src.features import Cache
from src.inference import predict_event
from src.io import ROOT, atomic_write, canonical, config, read_json, write_json
from src.recognition import fit_heads
from src.schema import Cluster, Prediction, group_events, read_manifest

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunPaths:
    """Filesystem inputs and destinations for a run."""

    manifest: Path = ROOT / "data" / "manifest.parquet"
    cache: Path = ROOT / "cache" / "embeddings"
    outputs: Path = ROOT / "outputs"
    config: Path = ROOT / "config.yaml"
    root: Path = ROOT


def write_predictions(out: Path, predictions: list[Prediction]) -> None:
    """Write equivalent JSON and CSV records, preserving nested values as JSON."""
    write_json(out / "predictions.json", predictions)

    def write_csv(path: Path) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(Prediction.__annotations__))
            writer.writeheader()
            for row in predictions:
                writer.writerow({name: canonical(value) if isinstance(value, (dict, list, bool)) else value
                                 for name, value in row.items()})

    atomic_write(out / "predictions.csv", write_csv)


def run(
    paths: RunPaths, offline: bool = False, ledger: list[dict[str, Any]] | None = None,
) -> tuple[list[Prediction], list[Cluster]]:
    """Run all stages. Callers changing the promotion ledger must hold the output lock."""
    settings = config(paths.config)
    rows = read_manifest(paths.manifest)
    events = group_events(rows)
    output = paths.outputs
    ledger_path = output / "adaptation_log.json"
    if ledger is None:
        ledger = read_json(ledger_path) if ledger_path.exists() else []
    overrides = {
        event: (entry["species"], role) for entry in ledger
        for role, members in entry["reviewed_events"].items() for event in members
    }
    missing = set(overrides) - set(events)
    if missing:
        raise ValueError(f"Promotion ledger refers to missing events: {sorted(missing)}")
    cache = Cache(paths.cache, settings, offline, paths.root)
    heads = fit_heads(rows, cache, settings, overrides)
    if not any(heads.values()):
        raise ValueError("No trainable species. Provide usable, labeled train records with foreground evidence.")
    for entry in ledger:
        names = [head[entry["species"]] for head in heads.values() if entry["species"] in head]
        if not any(head.threshold is not None for head in names):
            raise ValueError(f"Promotion {entry['species']} has insufficient usable validation media.")
    profiles = fit_profiles(rows)
    predictions = []
    vectors = {}
    for event, group in events.items():
        prediction, novel = predict_event(group, cache, heads, profiles, settings)
        predictions.append(prediction)
        if group[0]["split"] in ("test", "unlabeled") and not group[0]["synthetic_pairing"]:
            vectors[event] = novel
    clusters, plot = discover(predictions, vectors, events, settings)
    clusters.extend({**entry["cluster"], "name": entry["species"], "status": "promoted"} for entry in ledger)
    clusters.sort(key=lambda item: item["cluster_id"])
    gates = {
        modality: {label: {"threshold": head.threshold, "validation_events": head.calibration_events}
                   for label, head in by_name.items()}
        for modality, by_name in heads.items()
    }
    write_predictions(output, predictions)
    write_json(output / "clusters.json", clusters)
    write_json(output / "cluster_projection.json", plot)
    write_json(output / "run.json", {"seed": settings["seed"], "cache": {"hits": cache.hits,
                                                                          "computed": cache.computed},
                                     "media_errors": cache.errors, "class_gate_statistics": gates})
    review(predictions, settings, output, offline)
    write_json(ledger_path, ledger)
    LOG.info("Wrote %s event predictions and %s clusters. Cache hits=%s, computed=%s, media errors=%s.",
             len(predictions), len(clusters), cache.hits, cache.computed, len(cache.errors))
    return predictions, clusters


def output_lock(output: Path) -> FileLock:
    """Serialize runs and promotion transactions in the same output directory."""
    path = output / "runtime" / "pipeline.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(path, timeout=10)


def main() -> None:
    """Run the pipeline with a provided manifest or the built-in sample."""
    defaults = RunPaths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--manifest", type=Path, default=defaults.manifest)
    parser.add_argument("--cache", type=Path, default=defaults.cache)
    parser.add_argument("--outputs", type=Path, default=defaults.outputs)
    parser.add_argument("--config", type=Path, default=defaults.config)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    paths = RunPaths(args.manifest, args.cache, args.outputs, args.config)
    try:
        with output_lock(paths.outputs):
            if args.demo:
                from src.ingest.__main__ import build_manifest, read_inventory

                build_manifest(read_inventory(ROOT / "data" / "demo" / "inventory.csv"), paths.manifest)
            run(paths, args.offline)
    except (ValueError, OSError, ImportError) as exc:
        LOG.error("%s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
