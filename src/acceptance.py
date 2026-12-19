"""Verify released artifacts and reproducible offline inference."""

from __future__ import annotations

import argparse
import csv
import logging
import math
import tempfile
from dataclasses import replace
from pathlib import Path

from src.io import config, key, read_json
from src.pipeline import RunPaths, run
from src.schema import MODALITIES, STATES, Cluster, Prediction, group_events, read_manifest

LOG = logging.getLogger(__name__)


def require(condition: bool, error: str) -> None:
    """Treat failed acceptance criteria as command failures."""
    if not condition:
        raise ValueError(error)


def check(paths: RunPaths, submission: bool) -> None:
    """Check schemas, warm cache, replay, and submission-only Adaption provenance."""
    events = group_events(read_manifest(paths.manifest))
    predictions = read_json(paths.outputs / "predictions.json")
    clusters = read_json(paths.outputs / "clusters.json")
    reviews = read_json(paths.outputs / "adaption_log.json")
    metrics = read_json(paths.outputs / "legacy_metrics.json")
    require(len(predictions) == len(events) and {item["event_id"] for item in predictions} == set(events),
            "Predictions must contain exactly one record per manifest event.")
    known_cluster_ids = {item["cluster_id"] for item in clusters}
    for item in predictions:
        require(set(item) == set(Prediction.__annotations__), "Prediction contract mismatch.")
        require(item["state"] in STATES and (item["species"] is not None) == (item["state"] == "known"),
                f"Invalid outcome or species for {item['event_id']}.")
        require(item["cluster_id"] == -1 or item["cluster_id"] in known_cluster_ids, "Invalid cluster link.")
        require(set(item["modality_weights"]) == set(MODALITIES), "Modality weight fields missing.")
        weights = item["modality_weights"]
        require(math.isclose(sum(weights.values()), bool(item["modalities_used"]), abs_tol=1e-7),
                "Modality weights did not renormalize.")
        for field in ("confidence", "novelty_score", "eco_plausibility", "investigation_priority"):
            require(0 <= item[field] <= 1, f"{field} out of range.")
    for cluster in clusters:
        require(set(cluster) == set(Cluster.__annotations__), "Cluster contract mismatch.")
        require(cluster["size"] == len(cluster["member_event_ids"]), "Cluster size mismatch.")
    with (paths.outputs / "predictions.csv").open(newline="", encoding="utf-8") as handle:
        catalog = list(csv.DictReader(handle))
    require([item["event_id"] for item in catalog] == [item["event_id"] for item in predictions],
            "CSV and JSON must share the same event records.")
    LOG.info("PASS manifest, prediction and cluster contracts")
    require(len(reviews) == len(events), "Each event requires review provenance.")
    require(metrics["primary"]["events"] > 0, "No scored, nonsynthetic held-out events.")
    require(config(paths.config)["seed"] == metrics["seed"], "Evaluation seed differs from run config.")
    require(metrics["prediction_fingerprint"] == key(predictions), "Evaluation is stale. Run python -m src.evaluate --legacy.")
    LOG.info("PASS held-out evaluation and Adaption audit coverage")
    with tempfile.TemporaryDirectory() as folder:
        isolated = replace(paths, outputs=Path(folder))
        ledger = read_json(paths.outputs / "adaptation_log.json")
        replay, replay_clusters = run(isolated, offline=True, ledger=ledger)
        require(predictions == replay and clusters == replay_clusters, "Offline predictions differ on replay.")
        status = read_json(isolated.outputs / "run.json")
        require(status["cache"]["computed"] == 0 and status["cache"]["hits"] > 0,
                "Replay did not exclusively use cached embeddings.")
        replay_log = read_json(isolated.outputs / "adaption_log.json")
    LOG.info("PASS deterministic warm replay")
    if submission:
        require(any(item["mode"] == "cache_hit" and item["cache_origin"] == "adaption_api"
                    and item["response_id"] for item in replay_log),
                "Submission needs a genuine Adaption API response committed under cache/adaption "
                "and replayable offline. Run with ADAPTION_API_KEY, then copy verified runtime cache entries.")
        LOG.info("PASS genuine Adaption response replay")


def main() -> None:
    """Run the offline or stricter submission acceptance checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true")
    mode.add_argument("--submission", action="store_true")
    defaults = RunPaths()
    parser.add_argument("--manifest", type=Path, default=defaults.manifest)
    parser.add_argument("--cache", type=Path, default=defaults.cache)
    parser.add_argument("--outputs", type=Path, default=defaults.outputs)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        check(RunPaths(args.manifest, args.cache, args.outputs), args.submission)
    except (ValueError, OSError) as exc:
        LOG.error("FAIL %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
