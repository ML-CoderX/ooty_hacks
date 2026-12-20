"""Build the canonical data manifest and report input quality and event coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from random import Random
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..config import ProjectConfig, get_config
from ..logging_utils import configure_logging, get_logger
from ..schema import MANIFEST_ARROW_SCHEMA, atomic_write, is_noise_label, save_json, validate_manifest
from . import get_adapter
from .clean import clean_manifest, load_site_lookup, load_synonyms
from .fixtures import prepare_fixture
from .pairing import UNUSABLE, assign_splits, build_demo_events, load_species_map, summarize_events

LOG = get_logger(__name__)
DEMO_ADAPTERS = ("birdclef", "esc50", "camera_trap")
REAL_ADAPTERS = ("birdclef", "audio_index", "esc50", "camera_trap")


def _paths_for_demo(config: ProjectConfig, fixture: bool, require_real: bool) -> tuple[ProjectConfig, bool]:
    raw = config.paths.data / "raw"
    indicators = [
        raw / "birdclef" / "train_metadata.csv", raw / "birdclef" / "train_audio",
        raw / "birdclef" / "unlabeled_soundscapes", raw / "esc50" / "meta" / "esc50.csv",
        raw / "images" / "labels.csv",
    ]
    use_fixture = fixture or not any(path.exists() for path in indicators)
    if use_fixture and require_real:
        raise FileNotFoundError("No downloaded demo data. Run scripts/download_data.py or provide a local audio directory.")
    if not use_fixture:
        return config, False
    paths = config.paths.model_copy(update={"data": config.paths.data / "demo_fixture"})
    return config.model_copy(update={"paths": paths}), True


def _inputs(config: ProjectConfig, adapter_names: tuple[str, ...]) -> tuple[pd.DataFrame, dict[str, int], list[str]]:
    frames = []
    missing = []
    counts = {}
    for name in adapter_names:
        try:
            frame = get_adapter(name)(config).build_manifest()
        except FileNotFoundError:
            if len(adapter_names) == 1:
                raise
            LOG.warning("Adapter %s has no local source files", name)
            missing.append(name)
            continue
        counts[name] = len(frame)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        raise ValueError("No adapter returned media records. Verify the downloaded subset and metadata.")
    return pd.concat(frames, ignore_index=True), counts, missing


def _choose_holdouts(eligible: set[str], configured: list[str], count: int, seed: int) -> list[str]:
    fixed = set(configured) & eligible
    candidates = sorted(eligible - fixed)
    if count < 0 or (count and count >= len(candidates)):
        raise ValueError("Holdout count must leave at least one eligible class")
    return sorted(fixed | set(Random(seed).sample(candidates, count)))


def build_dataset(
    config: ProjectConfig, dataset: str, *, fixture: bool = False, require_real: bool = False,
    holdout_count: int = 0,
) -> tuple[Path, dict[str, Any]]:
    """Build and validate a source adapter, native events, or the pairing demo."""
    mappings = load_species_map(config.paths.data / "species_map.csv") if dataset == "demo" else []
    source_config, using_fixture = _paths_for_demo(config, fixture, require_real) if dataset == "demo" else (config, False)
    injected = prepare_fixture(source_config.paths.data, mappings) if using_fixture else None
    if using_fixture:
        LOG.info("Using the generated data-layer acceptance fixture")
    adapters = {"demo": DEMO_ADAPTERS, "real": REAL_ADAPTERS}.get(dataset, (dataset,))
    frame, source_counts, missing = _inputs(source_config, adapters)
    cleaned, audit = clean_manifest(
        frame, synonyms=load_synonyms(config.paths.data / "label_synonyms.csv"),
        site_lookup=load_site_lookup(source_config.paths.data / "site_metadata.csv"),
    )
    if dataset == "demo":
        manifest, holdout = build_demo_events(cleaned, mappings, config.seed, config.holdout_species, holdout_count)
    else:
        rows = [row.model_dump() for row in validate_manifest(cleaned)]
        for row in rows:
            if UNUSABLE.intersection(row["quality_flags"]) or row["label"] is None:
                row["split"] = "unlabeled"
        eligible = {row["label"] for row in rows if row["split"] != "unlabeled" and not is_noise_label(row["label"])}
        names = _choose_holdouts(eligible, config.holdout_species, holdout_count, config.seed)
        assign_splits(rows, config.seed, set(names))
        manifest = pd.DataFrame.from_records(rows, columns=cleaned.columns)
        holdout = {"species": names, "seed": config.seed,
                   "test_events": sorted({row["event_id"] for row in rows if row["label"] in names})}
    if using_fixture:
        manifest["source_dataset"] = "fixture:" + manifest["source_dataset"]
        manifest["quality_flags"] = manifest["quality_flags"].map(
            lambda flags: sorted(set(flags) | {"acceptance_fixture"})
        )
    rows = validate_manifest(manifest)
    holdout["fixture"] = using_fixture
    summary = summarize_events(manifest)
    audit.update(dataset=dataset, fixture=using_fixture, fixture_injections=injected, source_rows=source_counts,
                 missing_sources=missing, manifest_rows=len(rows),
                 pairing_surplus_rows=holdout.get("pairing_surplus_rows", 0), **summary)
    table = pa.Table.from_pylist([row.model_dump() for row in rows], schema=MANIFEST_ARROW_SCHEMA)
    table = table.replace_schema_metadata({
        b"stub": b"false", b"fixture": str(using_fixture).lower().encode("ascii"),
        b"dataset": dataset.encode("utf-8"),
    })
    atomic_write(config.paths.manifest, lambda path: pq.write_table(table, path))
    audit["manifest_sha256"] = hashlib.sha256(config.paths.manifest.read_bytes()).hexdigest()
    save_json(config.paths.outputs / "data_audit.json", audit)
    save_json(config.paths.outputs / "holdout.json", holdout)
    LOG.info("Wrote and validated %s media rows in %s", len(rows), config.paths.manifest)
    LOG.info("Duplicates removed=%s, missing values=%s, corrupt files=%s",
             audit["duplicates_removed"], audit["missing_values_total"], audit["corrupt_files"])
    LOG.info("Events per split %s", json.dumps(summary["events_per_split"], sort_keys=True))
    LOG.info("Modality coverage %s", json.dumps(summary["modality_coverage"], sort_keys=True))
    LOG.info("Per-species event counts %s", json.dumps(summary["per_species"], sort_keys=True))
    LOG.info("Holdout species %s", json.dumps(holdout["species"]))
    return config.paths.manifest, audit


def main() -> None:
    """Run the manifest build for the named adapter or pairing demo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", required=True, help="demo, real, birdclef, audio_index, esc50, camera_trap, ena24 or organizer",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fixture", action="store_true", help="Build demo from generated acceptance media")
    modes.add_argument("--require-real", action="store_true", help="Fail if no downloaded demo sources exist")
    args = parser.parse_args()
    if args.dataset != "demo" and (args.fixture or args.require_real):
        parser.error("--fixture and --require-real apply to --dataset demo")
    configure_logging()
    try:
        build_dataset(get_config(), args.dataset, fixture=args.fixture, require_real=args.require_real)
    except (OSError, ValueError, RuntimeError, NotImplementedError) as exc:
        LOG.error("%s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
