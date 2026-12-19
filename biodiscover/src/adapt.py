"""Image-prototype class growth and asynchronous, unverified Adaption profiles."""

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

import numpy as np
import pandas as pd
from filelock import FileLock

from .adaption_knowledge import _https
from .adaption_stage import RECIPE, AdaptionStage
from .config import ProjectConfig, get_config
from .logging_utils import configure_logging, get_logger
from .schema import AdaptionProfile, ClusterRecord, atomic_write, save_json, validate_manifest
from .vision import image_encoder_id, load_image_vector, unit

LOG = get_logger(__name__)
WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="biodiscover-adaption")


def _clusters_path(config: ProjectConfig) -> Path:
    return config.paths.outputs / "clusters.json"


def _update_cluster(config: ProjectConfig, cluster_id: int, updates: dict) -> bool:
    path = _clusters_path(config)
    if path.is_file():
        with FileLock(str(path) + ".lock", timeout=10):
            payload = json.loads(path.read_text(encoding="utf-8"))
            for record in payload["clusters"]:
                if record["cluster_id"] == cluster_id:
                    record.update(updates)
                    ClusterRecord.model_validate(record)
                    save_json(path, payload)
                    return True
    return False


def _process_profile(config: ProjectConfig, path: Path) -> None:
    stage = AdaptionStage(config, stage="U3")
    try:
        with FileLock(str(path) + ".lock", timeout=0):
            entry = json.loads(path.read_text(encoding="utf-8"))
            if entry.get("status") == "attached":
                return
            prompt = (
                "Summarize the supplied observations for a human reviewer. Use only these observations "
                "and provide a supporting HTTPS source for any biological claim. Return JSON with keys "
                "value (a short summary) and source_url, or null fields if unsupported. "
                + json.dumps(entry["context"], sort_keys=True, ensure_ascii=False)
            )
            frame = pd.DataFrame([{"prompt": prompt, "completion": ""}])
            result = stage.execute(frame, {"prompt": "prompt"}, {
                "hallucination_mitigation": True, "length": "concise",
                "blueprint": "Avoid extrapolation from sites or representative IDs. Unverified evidence only.",
            }, RECIPE, "cluster-profile")
            entry["status"] = result.status
            if result.path and result.job:
                exported = pd.read_parquet(result.path)
                for record in exported.to_dict("records"):
                    original = record.get("original_prompt")
                    if not isinstance(original, str):
                        original = record.get("prompt")
                    candidate = record.get("enhanced_completion")
                    if original != prompt or not isinstance(candidate, str):
                        continue
                    try:
                        profile = json.loads(candidate)
                    except (ValueError, TypeError):
                        continue
                    if (isinstance(profile, dict) and isinstance(profile.get("value"), str)
                            and 0 < len(profile["value"].strip()) <= 600 and _https(profile.get("source_url"))):
                        unverified = AdaptionProfile(
                            summary=profile["value"], source_url=profile["source_url"],
                            dataset_id=result.job.dataset_id, run_id=result.job.run_id,
                        )
                        profile_record = unverified.model_dump(mode="json")
                        attached = _update_cluster(config, entry["cluster_id"], {"adaption_profile": profile_record})
                        entry.update(status="attached" if attached else "profile_ready", profile=profile_record)
                        stage.record_profile(result, entry["cluster_id"], profile_record, attached=attached)
                        break
            save_json(path, entry)
    except (OSError, ValueError, RuntimeError) as exc:
        LOG.warning("Cluster profile remains queued (%s)", type(exc).__name__)
    finally:
        stage.close()


def process_adaption_queue(config: ProjectConfig) -> None:
    """Resume pending profile jobs after an application restart."""
    for path in sorted((config.paths.outputs / "adaption_queue").glob("*.json")):
        _process_profile(config, path)


def _queue_profile(config: ProjectConfig, cluster: ClusterRecord, species: str, altitudes: list[float]) -> None:
    if not config.adaption.enabled:
        AdaptionStage(config, stage="U3").skip("disabled")
        return
    path = config.paths.outputs / "adaption_queue" / f"{cluster.cluster_id}.json"
    save_json(path, {"status": "pending", "cluster_id": cluster.cluster_id, "context": {
        "species": species, "habitats": cluster.habitats, "altitudes_m": sorted(set(altitudes)),
        "sites": cluster.sites, "representative_ids": cluster.representative_ids,
    }})
    WORKER.submit(_process_profile, config, path)


def promote_cluster(
    cluster: ClusterRecord, species: str, reviewed_event_ids: Sequence[str], config: ProjectConfig,
) -> None:
    """Promote a reviewed image cluster and enqueue an independent provider profile."""
    name = " ".join(species.casefold().split())
    selected = list(dict.fromkeys(reviewed_event_ids))
    if not name or len(name) > 100 or cluster.status != "unnamed" or not set(selected) <= set(cluster.member_event_ids):
        raise ValueError("Supply a new name and reviewed event IDs belonging to an unnamed cluster")
    rows = validate_manifest(pd.read_parquet(config.paths.manifest))
    vectors = defaultdict(list)
    heights = []
    for row in rows:
        if row.event_id not in selected:
            continue
        if row.split != "unlabeled":
            raise ValueError("Only reviewed unlabeled events may be promoted")
        if row.altitude_m is not None and not row.synthetic_pairing:
            heights.append(row.altitude_m)
        if row.modality == "image" and not row.source_dataset.startswith(("fixture:", "stub_")):
            vector = load_image_vector(row.id, config)
            if vector is not None:
                vectors[row.event_id].append(vector)
    if len(vectors) < 4 or set(vectors) != set(selected):
        raise ValueError("Promotion requires at least four reviewed events with real cached image vectors")
    ordered = sorted(vectors)
    Random(config.seed).shuffle(ordered)
    val, train = ordered[:2], ordered[2:]
    averages = {event: unit(np.stack(items).mean(axis=0)) for event, items in vectors.items()}
    centroid = unit(np.stack([averages[event] for event in train]).mean(axis=0))
    distances = [max(0.0, 1 - float(averages[event] @ centroid)) for event in val]
    path = config.paths.heads / "image_prototypes.json"
    if not path.is_file():
        raise FileNotFoundError("Train the image prototype head before promotion")
    audit = config.paths.outputs / "adaptation_log.json"
    with FileLock(str(path) + ".lock", timeout=10):
        head = json.loads(path.read_text(encoding="utf-8"))
        if head["encoder"] != image_encoder_id(config):
            raise ValueError("Refit the image head with the current encoder before promotion")
        if name in head["prototypes"] or any(row.label == name and row.split == "train" for row in rows):
            raise ValueError("This species already exists in the training taxonomy")
        head["prototypes"][name] = centroid.tolist()
        head.setdefault("novelty_thresholds", {})[name] = float(np.quantile(distances, config.thresholds.novelty_quantile))
        save_json(path, head)
        _update_cluster(config, cluster.cluster_id, {"status": "promoted", "name": name})
        entries = json.loads(audit.read_text(encoding="utf-8")) if audit.is_file() else []
        entries.append({"action": "online_class_growth", "cluster_id": cluster.cluster_id, "species": name,
                        "reviewed_events": {"train": train, "val": val}, "embedding_recomputations": 0})
        atomic_write(audit, lambda temp: temp.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8"))
    _queue_profile(config, cluster, name, heights)


def main() -> None:
    """Resume asynchronously queued Adaption profiles from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--process-adaption-queue", action="store_true", required=True)
    parser.parse_args()
    configure_logging()
    process_adaption_queue(get_config())


if __name__ == "__main__":
    main()
