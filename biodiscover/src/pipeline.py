"""Run the file-based Biodiscover stages or their synthetic fixture equivalents."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock

from . import audio, classify, ecology, evaluate, explain, noise, stub as fixtures, vision
from .adaption_stage import AdaptionStage
from .adaption_knowledge import run_species_knowledge
from .config import ProjectConfig, get_config
from .ingest.build import build_dataset
from .logging_utils import configure_logging, get_logger
from .schema import (
    MANIFEST_ARROW_SCHEMA, ClusterRecord, Prediction, atomic_write, save_json, save_predictions, validate_manifest,
    validate_predictions,
)

LOG = get_logger(__name__)
STAGES = ("ingest", "adaption", "embed", "train", "predict", "cluster", "explain", "evaluate")


def _output(config: ProjectConfig, name: str) -> Path:
    return config.paths.outputs / name


def _artifact(path: Path, stub: bool) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing stage artifact {path}. Run its producer stage first.")
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or payload.get("stub") is not stub:
        raise ValueError(f"Artifact mode mismatch at {path}. Use matching --stub flags for all stages.")
    return payload


def _load_manifest(config: ProjectConfig, stub: bool) -> pd.DataFrame:
    path = config.paths.manifest
    if not path.is_file():
        raise FileNotFoundError(f"Missing manifest {path}. Run the ingest stage first.")
    table = pq.read_table(path)
    if (table.schema.metadata or {}).get(b"stub", b"false") != str(stub).lower().encode():
        raise ValueError(f"Manifest mode mismatch at {path}. Run ingest with the matching --stub flag.")
    frame = table.to_pandas()
    validate_manifest(frame)
    return frame


def stage_ingest(config: ProjectConfig, stub: bool, *, dataset: str | None, holdout_species: int) -> Path:
    """Build and validate the Parquet manifest."""
    if stub:
        manifest = fixtures.generate_manifest(config, holdout_species)
    else:
        if not dataset:
            raise ValueError("Provide --dataset for real ingestion or use --stub.")
        path, _ = build_dataset(config, dataset, holdout_count=holdout_species)
        return path
    validated = validate_manifest(manifest)
    table = pa.Table.from_pylist([item.model_dump() for item in validated], schema=MANIFEST_ARROW_SCHEMA)
    metadata = {**(table.schema.metadata or {}), b"stub": str(stub).lower().encode()}
    path = config.paths.manifest
    atomic_write(path, lambda temporary: pq.write_table(table.replace_schema_metadata(metadata), temporary))
    save_json(_output(config, "data_audit.json"), {
        "fixture": True, "manifest_rows": len(validated), "duplicates_removed": 0,
        "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "missing_value_rates": {key: float(value) for key, value in manifest.isna().mean().items()},
    })
    LOG.info("Manifest has %s media rows", len(validated))
    return path


def stage_embed(config: ProjectConfig, stub: bool) -> Path:
    """Read the manifest and populate the configured embedding cache."""
    manifest = _load_manifest(config, stub)
    if stub:
        return fixtures.embed_manifest(manifest, config)
    for modality, embed in (("image", vision.embed_images), ("audio", audio.embed_audio)):
        rows = manifest[manifest["modality"] == modality]
        if not rows.empty:
            embed(rows, config)
            if modality == "audio":
                noise.run_noise(config)
            else:
                evaluate.run_image_evaluation(config)
    return config.paths.embeddings


def stage_adaption(config: ProjectConfig, stub: bool) -> Path:
    """Run U1 after ingestion and before any embedding work."""
    if stub:
        AdaptionStage(config).skip("stub_pipeline")
    else:
        run_species_knowledge(config)
    return config.paths.outputs / "adaption_log.json"


def stage_train(config: ProjectConfig, stub: bool) -> Path:
    """Read the manifest and cache model heads or the fixture label roster."""
    manifest = _load_manifest(config, stub)
    if stub:
        return fixtures.train_fixture(manifest, config)
    with FileLock(str(_output(config, "clusters.json")) + ".lock", timeout=60):
        classify.train_heads(manifest, config)
    return config.paths.models


def _save_stage_predictions(path: Path, predictions: list[Prediction], stub: bool) -> None:
    items = validate_predictions(predictions)
    save_json(path, {"stub": stub, "predictions": [item.model_dump(mode="json") for item in items]})


def stage_predict(config: ProjectConfig, stub: bool) -> Path:
    """Read trained artifacts and save preliminary event decisions."""
    manifest = _load_manifest(config, stub)
    path = _output(config, "stages/predictions.raw.json")
    with FileLock(str(_output(config, "clusters.json")) + ".lock", timeout=60):
        if stub:
            head = _artifact(config.paths.heads / "stub.json", stub)
            predictions = fixtures.fixture_predictions(manifest, head["species"], config.seed)
        else:
            predictions = classify.predict_events(manifest, config)
        if {item.event_id for item in predictions} != set(manifest["event_id"]):
            raise ValueError("Predictions must cover every manifest event exactly once")
        _save_stage_predictions(path, predictions, stub)
    ecology.diversity_report(predictions, manifest, config=config, fixture=stub or None)
    return path


def stage_cluster(config: ProjectConfig, stub: bool) -> Path:
    """Read preliminary predictions and publish candidate groups and cluster links."""
    manifest = _load_manifest(config, stub)
    path = _output(config, "clusters.json")
    with FileLock(str(path) + ".lock", timeout=60):
        payload = _artifact(_output(config, "stages/predictions.raw.json"), stub)
        predictions = validate_predictions(payload["predictions"])
        if stub:
            linked, groups = fixtures.fixture_clusters(predictions, manifest, config.seed)
            points = fixtures.fixture_coordinates(linked, groups, config.seed)
            atomic_write(_output(config, "embedding_2d.parquet"), lambda temp: points.to_parquet(temp, index=False))
        else:
            from . import cluster

            linked, groups = cluster.cluster_events(predictions, manifest, config)
        save_json(path, {"stub": stub, "clusters": [item.model_dump(
            mode="json", exclude={"adaption_profile"} if item.adaption_profile is None else set(),
        ) for item in groups]})
        _save_stage_predictions(_output(config, "stages/predictions.clustered.json"), linked, stub)
    return path


def stage_explain(config: ProjectConfig, stub: bool) -> Path:
    """Read clustered decisions and publish final prediction JSON and CSV."""
    manifest = _load_manifest(config, stub)
    cluster_path = _output(config, "clusters.json")
    with FileLock(str(cluster_path) + ".lock", timeout=60):
        payload = _artifact(_output(config, "stages/predictions.clustered.json"), stub)
        predictions = validate_predictions(payload["predictions"])
        clusters = [ClusterRecord.model_validate(group) for group in _artifact(cluster_path, stub)["clusters"]]
        explained = explain.explain_events(predictions, manifest, config, clusters=clusters, stub=stub)
        json_path, _ = save_predictions(explained, config.paths.outputs, stub=stub)
    return json_path


def stage_evaluate(config: ProjectConfig, stub: bool) -> Path:
    """Delegate grading artifacts to the evaluation entry point."""
    _load_manifest(config, stub)
    evaluate.run_grading(config, stub=stub)
    return _output(config, "metrics.json")


def run_pipeline(
    config: ProjectConfig, *, stub: bool = False, dataset: str | None = None,
    skip_embed: bool = False, holdout_species: int = 0, stage: str | None = None, no_adaption: bool = False,
) -> None:
    """Execute the requested stage or all stages in dependency order."""
    if holdout_species < 0:
        raise ValueError("--holdout-species must be nonnegative")
    if stage is not None and stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}")
    if stage == "embed" and skip_embed:
        raise ValueError("--skip-embed cannot be combined with --stage embed")
    if stage not in (None, "ingest") and holdout_species:
        raise ValueError("--holdout-species applies to ingestion")
    if no_adaption:
        config = config.model_copy(update={"adaption": config.adaption.model_copy(update={"enabled": False})})
    operations: dict[str, Callable[..., Path]] = {
        "adaption": stage_adaption, "embed": stage_embed, "train": stage_train, "predict": stage_predict,
        "cluster": stage_cluster, "explain": stage_explain, "evaluate": stage_evaluate,
    }
    start = perf_counter()
    runtime_path = _output(config, "stage_runtime.json")
    manifest_path = config.paths.manifest
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path.is_file() else None
    timings = (json.loads(runtime_path.read_text(encoding="utf-8"))
               if stage and stage != "ingest" and runtime_path.is_file() else {})
    if timings.get("manifest_sha256") != digest:
        timings = {}
    timings["manifest_sha256"] = digest
    failures = timings.setdefault("failures", {})
    for name in (stage,) if stage else STAGES:
        if name == "embed" and skip_embed:
            LOG.info("embed skipped by request")
            continue
        started = perf_counter()
        try:
            if name == "ingest":
                path = stage_ingest(config, stub, dataset=dataset, holdout_species=holdout_species)
                timings["manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            else:
                path = operations[name](config, stub)
        except Exception as exc:
            failures[name] = type(exc).__name__
            timings[name] = perf_counter() - started
            save_json(runtime_path, timings)
            raise
        failures.pop(name, None)
        timings[name] = perf_counter() - started
        save_json(runtime_path, timings)
        LOG.info("%s -> %s", name, path)
    LOG.info("Completed %s in %.2f s (stub=%s)", stage or "pipeline", perf_counter() - start, stub)


def main() -> None:
    """Parse flags and run the selected stage or pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stub", action="store_true", help="Use deterministic synthetic data and outputs")
    parser.add_argument(
        "--dataset", metavar="NAME", help="real for unpaired sources, demo for synthetic pairs, or a registered adapter",
    )
    parser.add_argument("--skip-embed", action="store_true", help="Skip embedding and reuse existing cache")
    parser.add_argument("--holdout-species", type=int, default=0, metavar="N", help="Number of withheld species")
    parser.add_argument("--stage", choices=STAGES, help="Run a single stage using existing artifacts")
    parser.add_argument("--no-adaption", action="store_true", help="Disable Adaption calls, priors and text blending")
    args = parser.parse_args()
    configure_logging()
    try:
        run_pipeline(get_config(), **vars(args))
    except (ValueError, OSError, KeyError, NotImplementedError) as exc:
        LOG.error("%s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
