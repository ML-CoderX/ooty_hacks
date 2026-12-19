"""Review candidate clusters and grow calibrated species heads from cached media."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from random import Random

import numpy as np
import pandas as pd
from filelock import FileLock
from threadpoolctl import threadpool_limits

from .adaption_knowledge import _https
from .adaption_stage import RECIPE, AdaptionStage
from .classify import (MODALITIES, fit_species_head, fitting_splits, load_embeddings, load_head, save_head,
                       species_rows)
from .cluster import _quality, build_cluster, save_coordinates
from .config import ProjectConfig, get_config
from .logging_utils import configure_logging, get_logger
from .novelty import fit_open_set_gate, load_gate, save_gate
from .schema import (AdaptionProfile, Candidate, ClusterRecord, Prediction, State, atomic_write, save_json,
                     save_predictions, validate_manifest, validate_predictions)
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


def _promote_prototype(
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


def _review_path(config: ProjectConfig) -> Path:
    return config.paths.models / "adaptation_exemplars.json"


def _review_entries(config: ProjectConfig) -> list[dict]:
    path = _review_path(config)
    return json.loads(path.read_text(encoding="utf-8"))["classes"] if path.is_file() else []


def _confirmed(row: Prediction, name: str) -> Prediction:
    return row.model_copy(update={
        "state": State.KNOWN, "species": name, "cluster_id": -1, "explanation": "human_confirmed",
        "confidence": 1.0, "top_k": [Candidate(species=name, prob=1.0)], "top_k_final": [Candidate(species=name, prob=1.0)],
        "novelty_score": 0.0, "investigation_priority": 0.0, "eco_surprise": False,
        "explanation_inputs": row.explanation_inputs.model_copy(update={
            "human_confirmed": True, "novelty_gates": [], "ecology_components": {},
        }),
        "evidence_breakdown": {},
    })


def reviewed_predictions(predictions: list[Prediction], config: ProjectConfig) -> list[Prediction]:
    """Carry human-confirmed labels forward when the prediction stage is rerun."""
    names = {event: entry["name"] for entry in _review_entries(config) for event in entry["members"]}
    return [_confirmed(row, names[row.event_id]) if row.event_id in names else row for row in predictions]


def _review_clusters(config: ProjectConfig) -> dict:
    payload = json.loads(_clusters_path(config).read_text(encoding="utf-8"))
    if payload.get("stub"):
        raise ValueError("Review actions require a fitted discovery run")
    payload["clusters"] = [ClusterRecord.model_validate(item) for item in payload["clusters"]]
    return payload


def _candidate(payload: dict, cluster_id: int) -> ClusterRecord:
    cluster = next((item for item in payload["clusters"] if item.cluster_id == cluster_id), None)
    if cluster is None:
        raise ValueError(f"Unknown cluster {cluster_id}")
    if cluster.status != "unnamed":
        raise ValueError(f"Cluster {cluster_id} is already {cluster.status}")
    return cluster


def _prediction_paths(config: ProjectConfig) -> list[Path]:
    return [config.paths.outputs / name for name in
            ("predictions.json", "stages/predictions.clustered.json", "stages/predictions.raw.json")
            if (config.paths.outputs / name).is_file()]


def _write_reviews(config: ProjectConfig, payload: dict, updates: dict[str, int], names: dict[str, str]) -> None:
    from .explain import explain_all, write_investigation_queue

    root = config.paths.outputs
    coords_path = root / "embedding_2d.parquet"
    for path in _prediction_paths(config):
        if path.name == "predictions.raw.json" and not names:
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        predictions = validate_predictions(raw["predictions"])
        revised = [_confirmed(row, names[row.event_id]) if row.event_id in names else
                   row.model_copy(update={"cluster_id": updates[row.event_id], "evidence_breakdown": {}})
                   if row.event_id in updates else row
                   for row in predictions]
        if path.name == "predictions.json":
            manifest = pd.read_parquet(config.paths.manifest) if config.paths.manifest.is_file() else None
            revised = explain_all(revised, manifest, clusters=payload["clusters"], config=config,
                                  stub=raw.get("stub", False))
            save_predictions(revised, path, stub=raw.get("stub", False))
            write_investigation_queue(revised, config)
        else:
            raw["predictions"] = [row.model_dump(mode="json") for row in validate_predictions(revised)]
            save_json(path, raw)
    if coords_path.is_file():
        coordinates = pd.read_parquet(coords_path)
        edited = coordinates["event_id"].isin(updates)
        coordinates.loc[edited, "cluster_id"] = coordinates.loc[edited, "event_id"].map(updates).astype(int)
        confirmed = coordinates["event_id"].isin(names)
        coordinates.loc[confirmed, ["state", "cluster_id"]] = [State.KNOWN.value, -1]
        save_coordinates(coordinates, coords_path)
    save_json(_clusters_path(config), {**payload, "clusters": [item.model_dump(mode="json") for item in payload["clusters"]]})


def _review_files(config: ProjectConfig) -> list[Path]:
    return [*_prediction_paths(config), _clusters_path(config),
            config.paths.outputs / "predictions.csv", config.paths.outputs / "embedding_2d.parquet",
            config.paths.outputs / "investigation_queue.csv"]


@contextmanager
def _rollback_files(paths: list[Path]):
    """Restore the previous artifacts if publishing a review fails partway."""
    original = {path: path.read_bytes() if path.is_file() else None for path in dict.fromkeys(paths)}
    try:
        yield
    except Exception:
        for path, contents in original.items():
            if contents is None:
                path.unlink(missing_ok=True)
            elif not path.is_file() or path.read_bytes() != contents:
                atomic_write(path, lambda temporary: temporary.write_bytes(contents))
        raise


def _split_review(events: list[str], support: dict[str, set[str]], config: ProjectConfig) -> dict[str, str]:
    rng = Random(config.seed)
    n_val = min(len(events) - 2, max(2, round(len(events) * config.adaptation.validation_fraction)))
    proposals = [set(rng.sample(events, n_val)) for _ in range(64)]
    validation = max(proposals, key=lambda selected: sum(bool(items & selected) and len(items - selected) >= 2
                                                         for items in support.values()))
    return {event: "val" if event in validation else "train" for event in events}


def _review_rows(manifest: pd.DataFrame, entry: dict, modality: str, split: str) -> pd.DataFrame:
    rows = manifest.loc[manifest["modality"].eq(modality)
                        & manifest["event_id"].map(entry["splits"]).eq(split)].copy()
    rows["label"] = entry["name"]
    return rows


def reviewed_training_splits(
    manifest: pd.DataFrame, modality: str, config: ProjectConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, frozenset[str]]:
    """Reconstruct reviewed labels for a subsequent deployment retrain."""
    entries = _review_entries(config)
    train, val = fitting_splits(manifest, modality, config)
    previously_reviewed = {event for item in entries for event in item["members"]}
    applicable = [entry for entry in entries if modality in entry["modalities"]]
    train = pd.concat([train.loc[~train["event_id"].isin(previously_reviewed)],
                       *[_review_rows(manifest, entry, modality, "train") for entry in applicable]])
    val = pd.concat([val.loc[~val["event_id"].isin(previously_reviewed)],
                     *[_review_rows(manifest, entry, modality, "val") for entry in applicable]])
    promoted = frozenset(entry["name"] for entry in applicable if entry["name"] in set(train["label"]))
    return train, val, promoted


def _replay(rows: pd.DataFrame, config: ProjectConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.seed)
    result = []
    for _, group in rows.sort_values("id").drop_duplicates(["label", "event_id"]).groupby("label", sort=True):
        result.append(group.iloc[rng.permutation(len(group))[:config.adaptation.replay_per_class]])
    return pd.concat(result, ignore_index=True)


def _accuracy(head, test: pd.DataFrame, embeddings) -> tuple[int, int]:
    if test.empty:
        return 0, 0
    probabilities = head.probabilities(embeddings, test["id"].tolist())
    available = probabilities.notna().all(axis=1)
    correct = probabilities.loc[available].idxmax(axis=1).eq(test.set_index("id").loc[available, "label"])
    return int(correct.sum()), len(test)


def promote_cluster(
    cluster_id: int | ClusterRecord, name: str, confirm_by: str | Sequence[str],
    config: ProjectConfig | None = None,
) -> dict | None:
    """Promote an unnamed cluster using cached media and an identified human reviewer."""
    config = config or get_config()
    if isinstance(cluster_id, ClusterRecord):
        # Older prototype-only callers supply their reviewed IDs as the third argument.
        if isinstance(confirm_by, str):
            raise ValueError("Use the numeric cluster ID for calibrated class growth")
        _promote_prototype(cluster_id, name, confirm_by, config)
        return None

    clean_name = " ".join(name.split())
    if not clean_name or len(clean_name) > 100 or not isinstance(confirm_by, str) or not confirm_by.strip():
        raise ValueError("Supply a species name and the identity of the confirming reviewer")
    cluster_path = _clusters_path(config)
    with FileLock(str(cluster_path) + ".lock", timeout=60), threadpool_limits(limits=2):
        payload = _review_clusters(config)
        cluster = _candidate(payload, cluster_id)
        if cluster.environmental_artifact:
            raise ValueError("The cluster is flagged as an environmental artifact")
        manifest = pd.read_parquet(config.paths.manifest)
        members = sorted(cluster.member_event_ids)
        if len(members) < 4 or not set(members) <= set(manifest["event_id"]):
            raise ValueError("Promotion requires at least four reviewed events from the current manifest")
        previous = _review_entries(config)
        prior_members = {event for item in previous for event in item["members"]}
        if prior_members.intersection(members):
            raise ValueError("The cluster contains events that have already been promoted")
        heads = {modality: load_head(modality, config) for modality in MODALITIES
                 if (config.paths.models / f"{modality}_head.joblib").is_file()}
        if any(clean_name.casefold() == label.casefold() for head in heads.values() for label in head.classes):
            raise ValueError("This name already exists in the trained taxonomy")
        caches = {modality: load_embeddings(modality, manifest, config, refit_noise=bool(config.holdout_species))
                  for modality in heads}
        pairs = manifest.loc[manifest["event_id"].isin(members)]
        support = {modality: set(pairs.loc[pairs["modality"].eq(modality)
                   & pairs["id"].isin(cache.vectors) & ~pairs["id"].isin(cache.noise_ids), "event_id"])
                   for modality, cache in caches.items()}
        usable = sorted(set().union(*support.values())) if support else []
        if len(usable) < 4:
            raise ValueError("Promotion requires at least four events with cached biological media")
        splits = _split_review(usable, support, config)
        entry = {"name": clean_name, "members": members, "splits": splits, "modalities": []}
        excluded = prior_members | set(members)
        trained, checks = {}, {}
        total_before = total_after = total_test = 0
        for modality, old_head in heads.items():
            ids = support[modality]
            new_train = {event for event in ids if splits[event] == "train"}
            new_val = ids - new_train
            if len(new_train) < 2 or not new_val:
                checks[modality] = {"status": "insufficient_reviewed_media"}
                continue
            cache = caches[modality]
            old_train, old_val = fitting_splits(manifest, modality, config)
            # A deployed class can have originated in a prior review rather than the raw manifest.
            old_train = old_train.loc[old_train["label"].isin(old_head.classes) & ~old_train["event_id"].isin(excluded)]
            old_val = old_val.loc[old_val["label"].isin(old_head.classes) & ~old_val["event_id"].isin(excluded)]
            history = [item for item in previous if modality in item["modalities"] and item["name"] in old_head.classes]
            train = pd.concat([old_train, *[_review_rows(manifest, item, modality, "train") for item in history],
                               _review_rows(manifest, entry, modality, "train").loc[lambda f: f["event_id"].isin(new_train)]])
            val = pd.concat([old_val, *[_review_rows(manifest, item, modality, "val") for item in history],
                             _review_rows(manifest, entry, modality, "val").loc[lambda f: f["event_id"].isin(new_val)]])
            train = _replay(train.loc[train["id"].isin(cache.vectors) & ~train["id"].isin(cache.noise_ids)], config)
            head = fit_species_head(modality, train, val, cache, config, initial_head=old_head)
            original = load_gate(modality, config).model
            settings = config.novelty.model_copy(update={"weights": original.weights, "k": original.k,
                                                          "pca_dims": int(original.pca.n_components_)})
            gate = fit_open_set_gate(head, train, val, cache, config.model_copy(update={"novelty": settings}),
                                     promoted=frozenset([clean_name, *[item["name"] for item in history]]))
            test = species_rows(manifest, modality, "test")
            test = test.loc[test["label"].isin(old_head.classes) & ~test["event_id"].isin(excluded)]
            before, count = _accuracy(old_head, test, cache)
            after, _ = _accuracy(head, test, cache)
            total_before += before
            total_after += after
            total_test += count
            checks[modality] = {
                "status": "measured" if count else "no_old_test_examples",
                "accuracy_before": before / count if count else None, "accuracy_after": after / count if count else None,
                "forgetting_delta_points": 100 * (after - before) / count if count else None, "test_count": count,
                "thresholds": asdict(gate.thresholds), "replay_counts": train.groupby("label").size().to_dict(),
                "new_validation_events": sorted(new_val),
            }
            trained[modality] = (head, gate)
            entry["modalities"].append(modality)
        if not trained:
            raise ValueError("At least one modality needs two reviewed training events and one held-out review event")
        audit = config.paths.outputs / "adaptation_log.json"
        log = json.loads(audit.read_text(encoding="utf-8")) if audit.is_file() else []
        record = {"action": "online_class_growth", "timestamp": datetime.now(timezone.utc).isoformat(),
                  "cluster_id": cluster_id, "size": cluster.size, "name": clean_name, "species": clean_name,
                  "confirm_by": confirm_by.strip(), "reviewed_events": splits, "modalities": checks,
                  "old_class_accuracy_before": total_before / total_test if total_test else None,
                  "old_class_accuracy_after": total_after / total_test if total_test else None,
                  "forgetting_delta_points": 100 * (total_after - total_before) / total_test if total_test else None,
                  "embedding_recomputations": 0}
        log.append(record)
        updates = {event: -1 for event in members}
        payload["clusters"] = [item.model_copy(update={"status": "promoted", "name": clean_name})
                               if item.cluster_id == cluster_id else item for item in payload["clusters"]]
        artifacts = [config.paths.models / f"{modality}_{suffix}.joblib"
                     for modality in trained for suffix in ("head", "novelty")]
        with _rollback_files([*_review_files(config), *artifacts, audit, _review_path(config),
                              config.paths.models / "thresholds.json"]):
            for head, gate in trained.values():
                save_head(head, config)
                save_gate(gate, config)
            save_json(_review_path(config), {"classes": [*previous, entry]})
            _write_reviews(config, payload, updates, dict.fromkeys(members, clean_name))
            atomic_write(audit, lambda temp: temp.write_text(json.dumps(log, indent=2, allow_nan=False) + "\n", encoding="utf-8"))
        return record


def merge_clusters(a: int, b: int, config: ProjectConfig | None = None) -> ClusterRecord:
    """Merge two unnamed candidates into A and recompute its geometry and artifact checks."""
    config = config or get_config()
    if a == b:
        raise ValueError("Choose two distinct clusters")
    with FileLock(str(_clusters_path(config)) + ".lock", timeout=60):
        payload = _review_clusters(config)
        first, second = _candidate(payload, a), _candidate(payload, b)
        members = set(first.member_event_ids) | set(second.member_event_ids)
        coordinates = pd.read_parquet(config.paths.outputs / "embedding_2d.parquet")
        points = coordinates.loc[coordinates["event_id"].isin(members)]
        if len(points) != len(members) or points[["x", "y"]].isna().any().any():
            raise ValueError("Both clusters need complete discovery coordinates before merging")
        prediction_path = next(iter(_prediction_paths(config)), None)
        if prediction_path is None:
            raise FileNotFoundError("Cluster merging requires the discovery predictions")
        rows = validate_predictions(json.loads(prediction_path.read_text(encoding="utf-8"))["predictions"])
        merged = build_cluster(a, points, pd.read_parquet(config.paths.manifest), {row.event_id: row for row in rows},
                               config, _quality(config, "audio", "snr_db"), _quality(config, "image", "blur"))
        payload["clusters"] = [merged if item.cluster_id == a else item for item in payload["clusters"] if item.cluster_id != b]
        with _rollback_files(_review_files(config)):
            _write_reviews(config, payload, dict.fromkeys(members, a), {})
        return merged


def reject_cluster(cluster_id: int, reason: str, config: ProjectConfig | None = None) -> ClusterRecord:
    """Record why a candidate was rejected and remove its active links."""
    config = config or get_config()
    if not reason.strip():
        raise ValueError("Supply a reason for rejection")
    with FileLock(str(_clusters_path(config)) + ".lock", timeout=60):
        payload = _review_clusters(config)
        cluster = _candidate(payload, cluster_id)
        rejected = cluster.model_copy(update={"status": "rejected", "rejection_reason": reason.strip()})
        payload["clusters"] = [rejected if item.cluster_id == cluster_id else item for item in payload["clusters"]]
        with _rollback_files(_review_files(config)):
            _write_reviews(config, payload, dict.fromkeys(cluster.member_event_ids, -1), {})
        return rejected


def main() -> None:
    """Resume asynchronously queued Adaption profiles from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--process-adaption-queue", action="store_true", required=True)
    parser.parse_args()
    configure_logging()
    process_adaption_queue(get_config())


if __name__ == "__main__":
    main()
