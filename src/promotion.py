"""Online class growth using reviewer-selected cached exemplars."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone

from src.ingest.__main__ import normalize_label
from src.io import config, key, read_json
from src.pipeline import RunPaths, output_lock, run
from src.schema import NOISE, group_events, read_manifest


def promote(paths: RunPaths, cluster_id: int, name: str, approved_events: list[str]) -> None:
    """Assign reviewed cluster events to training and held-out calibration roles."""
    name = normalize_label(name, {})
    if name in (None, NOISE, "unidentified") or len(name) > 100:
        raise ValueError("Provide a new species name of at most 100 characters.")
    with output_lock(paths.outputs):
        clusters = read_json(paths.outputs / "clusters.json")
        ledger = read_json(paths.outputs / "adaptation_log.json")
        rows = read_manifest(paths.manifest)
        events = group_events(rows)
        if name in {row["label"] for row in rows if row["split"] in ("train", "val")} | {
            entry["species"] for entry in ledger
        }:
            raise ValueError(f"{name!r} is already reserved by a known class.")
        cluster = next((item for item in clusters if item["cluster_id"] == cluster_id and item["status"] == "unnamed"), None)
        if cluster is None:
            raise ValueError(f"No unnamed cluster {cluster_id}. Refresh the predictions.")
        approved = set(approved_events)
        if not approved <= set(cluster["member_event_ids"]):
            raise ValueError("Reviewed events must belong to the selected cluster.")
        used = {event for item in ledger for role in item["reviewed_events"].values() for event in role}
        if any(event in used or events[event][0]["split"] != "unlabeled" for event in approved):
            raise ValueError("Promotion requires fresh unlabeled observations. Test events stay held out.")
        settings = config(paths.config)
        required = int(settings["minimum_calibration_events"])
        if len(approved) < required + 2:
            raise ValueError(f"Review at least {required + 2} independent unlabeled events.")
        ordered = sorted(approved, key=lambda event: key([settings["seed"], event]))
        entry = {
            "action": "online_class_growth", "species": name, "cluster_id": cluster_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "reviewed_events": {"train": ordered[required:], "val": ordered[:required]},
            "embedding_models_retrained": False, "embedding_recomputations": 0,
            "updated": ["lightweight_heads", "class_novelty_statistics"], "cluster": cluster,
        }
        run(paths, offline=True, ledger=[*ledger, entry])


def main() -> None:
    """Promote an explicitly reviewed cluster through the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cluster_id", type=int)
    parser.add_argument("name")
    parser.add_argument("--approve", action="append", required=True, metavar="EVENT")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    promote(RunPaths(), args.cluster_id, args.name, args.approve)


if __name__ == "__main__":
    main()
