"""Evaluate held-out predictions and the incremental effect of Adaption text."""

import argparse
import json
from collections import defaultdict
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from pandas import DataFrame
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score
from filelock import FileLock

from .classify import fit_image_head, training_image_vectors
from .config import ProjectConfig, get_config
from .logging_utils import configure_logging, get_logger
from .schema import ClusterRecord, Prediction, State, is_noise_label, save_json
from .vision import adaption_text_vectors, load_image_vector, unit

LOG = get_logger(__name__)
METRICS = ("few_shot_accuracy", "heldout_novelty_auroc")


def binary_noise_metrics(truth: list[int], predicted: list[int]) -> dict[str, Any]:
    """Report both classes on source-disjoint held-out windows."""
    classes = ["noise", "biological"]
    matrix = confusion_matrix(truth, predicted, labels=[0, 1]).tolist()
    if len(set(truth)) < 2:
        return {"status": "unmeasured", "reason": "both_heldout_classes_required",
                "labels": classes, "confusion_matrix": matrix}
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=[0, 1], zero_division=0,
    )
    return {"status": "measured", "labels": classes, "confusion_matrix": matrix,
            "per_class": {label: {"precision": float(precision[i]), "recall": float(recall[i]),
                                  "f1": float(f1[i]), "support": int(support[i])}
                          for i, label in enumerate(classes)}}


def save_audio_evaluation(config: ProjectConfig, noise: dict, degradation: dict | None) -> None:
    """Merge the audio benchmark into the existing evaluation artifact."""
    path = config.paths.outputs / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock", timeout=10):
        current = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        current["audio_noise"] = noise
        if degradation is not None:
            current["audio_degradation"] = degradation
        save_json(path, current)


def empty_effect(reason: str) -> dict[str, Any]:
    """Represent unmeasured data with null scores."""
    return {"status": "unmeasured", "reason": reason, "without_adaption": dict.fromkeys(METRICS),
            "with_adaption": dict.fromkeys(METRICS), "support": {}}


def compare_image_heads(
    training: dict[str, list[np.ndarray]], test: list[tuple[str, np.ndarray]], text: dict[str, np.ndarray],
    *, all_training_labels: set[str], blend_weight: float, few_shot_labels: set[str] | None = None,
) -> dict[str, Any]:
    """Score both arms with the same test events and train-only image centroids."""
    if not training or not test:
        return empty_effect("missing_train_or_test_image_vectors")
    classes = set(training)
    few = ({label for label in classes if 1 <= len(training[label]) <= 5} if few_shot_labels is None
           else classes & few_shot_labels)
    observed = [(label, vector) for label, vector in test if label in classes or label not in all_training_labels]
    novelty_truth = [label not in all_training_labels for label, _ in observed]

    def measure(prototypes: dict[str, np.ndarray]) -> dict[str, float | None]:
        head = fit_image_head(training, prototypes, blend_weight)
        scored = [(label, head.scores(vector)) for label, vector in observed]
        correct = [max(scores, key=scores.get) == label for label, scores in scored if label in few]
        novelty = [1 - max(scores.values()) for _, scores in scored]
        return {
            "few_shot_accuracy": float(np.mean(correct)) if correct else None,
            "heldout_novelty_auroc": float(roc_auc_score(novelty_truth, novelty)) if len(set(novelty_truth)) == 2 else None,
        }

    usable = {label: vector for label, vector in text.items() if label in classes}
    baseline = measure({})
    supported = any(value is not None for value in baseline.values())
    active = bool(usable and blend_weight and supported)
    return {
        "status": "measured" if active else "baseline_only" if supported else "unmeasured",
        "reason": None if active else "no_blended_descriptions" if supported else "insufficient_evaluation_support",
        "without_adaption": baseline, "with_adaption": measure(usable) if active else dict.fromkeys(METRICS),
        "support": {"few_shot_test_events": sum(label in few for label, _ in observed),
                    "few_shot_classes": sorted(few), "known_test_events": len(observed) - sum(novelty_truth),
                    "heldout_test_events": sum(novelty_truth), "text_blended_classes": sorted(usable),
                    "blend_weight": blend_weight},
    }


def adaption_effect(manifest: DataFrame, config: ProjectConfig) -> dict[str, Any]:
    """Run the few-shot and novelty comparison on real cached features."""
    real = manifest.loc[~manifest["source_dataset"].astype(str).str.startswith(("fixture:", "stub_"))]
    if real.empty:
        return empty_effect("synthetic_manifest")
    training = training_image_vectors(real, config)
    if not training:
        return empty_effect("missing_train_image_vectors")
    images = real[(real["modality"] == "image") & real["label"].notna()]
    train_counts = images.loc[images["split"] == "train", "label"].value_counts()
    all_training = {label for label in train_counts.index if not is_noise_label(label)}
    few_shot_labels = {label for label in all_training if train_counts[label] <= 5}
    by_event = defaultdict(list)
    for row in images.loc[images["split"] == "test"].to_dict("records"):
        if not is_noise_label(row["label"]):
            vector = load_image_vector(row["id"], config)
            if vector is not None:
                by_event[row["event_id"]].append((row["label"], vector))
    test = [(items[0][0], unit(np.stack([vector for _, vector in items]).mean(axis=0)))
            for items in by_event.values() if len({label for label, _ in items}) == 1]
    if not test:
        return empty_effect("missing_test_image_vectors")
    try:
        text = adaption_text_vectors(config, set(training))
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        LOG.warning("Adaption text encoding unavailable (%s)", type(exc).__name__)
        text = {}
    result = compare_image_heads(training, test, text, all_training_labels=all_training,
                                 blend_weight=config.adaption.blend_weight, few_shot_labels=few_shot_labels)
    if not config.adaption.enabled:
        result["reason"] = "adaption_disabled"
    return result


def evaluate_predictions(
    predictions: list[Prediction], clusters: list[ClusterRecord], manifest: DataFrame, config: ProjectConfig,
) -> dict[str, Any]:
    """Measure exact known-species decisions and the separate image ablation."""
    if manifest["source_dataset"].astype(str).str.startswith(("fixture:", "stub_")).all():
        return {"known_test_accuracy": None, "known_test_events": 0, "cluster_count": len(clusters),
                "adaption_effect": empty_effect("synthetic_manifest")}
    test = manifest[manifest["split"] == "test"]
    train = {label for label in manifest.loc[manifest["split"] == "train", "label"].dropna() if not is_noise_label(label)}
    by_id = {item.event_id: item for item in predictions}
    matches = []
    for event, rows in test.groupby("event_id"):
        labels = {label for label in rows["label"].dropna() if not is_noise_label(label)}
        if len(labels) == 1 and labels <= train and event in by_id:
            prediction = by_id[event]
            matches.append(prediction.state == State.KNOWN and prediction.species in labels)
    return {"known_test_accuracy": float(np.mean(matches)) if matches else None, "known_test_events": len(matches),
            "cluster_count": len(clusters), "adaption_effect": adaption_effect(manifest, config)}


def main() -> None:
    """Update the ablation section without requiring multimodal predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaption-effect", action="store_true", required=True)
    parser.add_argument("--no-adaption", action="store_true")
    args = parser.parse_args()
    configure_logging()
    config = get_config()
    if args.no_adaption:
        config = config.model_copy(update={"adaption": config.adaption.model_copy(update={"enabled": False})})
    if config.paths.manifest.is_file():
        table = pq.read_table(config.paths.manifest)
        metadata = table.schema.metadata or {}
        effect = (empty_effect("synthetic_manifest") if any(metadata.get(flag) == b"true" for flag in (b"fixture", b"stub"))
                  else adaption_effect(table.to_pandas(), config))
    else:
        effect = empty_effect("missing_manifest")
    path = config.paths.outputs / "metrics.json"
    current = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    save_json(path, {**current, "adaption_effect": effect})
    LOG.info("Adaption ablation %s", json.dumps(effect, sort_keys=True))


if __name__ == "__main__":
    main()
