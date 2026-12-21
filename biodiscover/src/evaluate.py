"""Publish the Biodiscover grading report and expose diagnostic scoring helpers."""

import argparse
import hashlib
import json
import os
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from pandas import DataFrame
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score, roc_curve
from filelock import FileLock

from .classify import (MODALITIES, MediaEmbeddings, SpeciesHead, expected_calibration_error, fit_image_head, load_embeddings, load_head,
                       species_rows, training_image_vectors)
from .config import ROOT, ProjectConfig, get_config
from .logging_utils import configure_logging, get_logger
from .schema import ClusterRecord, ManifestRow, Prediction, State, atomic_write, is_noise_label, save_json
from .vision import (adaption_text_vectors, degrade_image, encode_images, image_encoder_id, image_manifest_digest,
                     image_occlusion, image_truth, load_image_vector, load_image_views, manifest_images,
                     measure_image_quality, unit)
from .vision_signal import blur_score, image_views, load_image, pixel_quality

if TYPE_CHECKING:
    from .novelty import OpenSetGate

LOG = get_logger(__name__)
METRICS = ("few_shot_accuracy", "heldout_novelty_auroc")


def fusion_classification_metrics(samples: list[tuple[str, dict[str, float]]], bins: int) -> dict:
    """Measure closed-set top-1 performance on a shared event cohort."""
    if not samples:
        return {"events": 0, "accuracy": None, "macro_f1": None, "ece": None}
    labels = sorted({label for truth, probs in samples for label in (truth, *probs)})
    probabilities = np.array([[probs.get(label, 0) for label in labels] for _, probs in samples])
    truth = np.searchsorted(labels, [target for target, _ in samples])
    predicted = probabilities.argmax(axis=1)
    return {"events": len(samples), "accuracy": float(np.mean(predicted == truth)),
            "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
            "ece": expected_calibration_error(probabilities, truth, bins)}


def fusion_evaluation(manifest: DataFrame, config: ProjectConfig, *, fixture: bool = False) -> dict:
    """Run the five test ablations and mutually exclusive simulated modality dropout."""
    from .ecology import EcologyPrior, diversity_report, event_context
    from .fusion import MODALITIES, combine_modalities
    from .fusion_events import event_prediction, group_events
    from .fusion_inputs import collect_observations, dropout_assignments, reliability_for

    synthetic = manifest["source_dataset"].astype(str).str.startswith(("fixture:", "stub_")).all()
    if fixture:
        from .fusion_fixture import fixture_observations

        observations, reliability = fixture_observations(manifest, config)
    else:
        observations, heads = collect_observations(manifest, config)
        if not heads:
            return {"status": "unmeasured", "reason": "missing_calibrated_species_heads", "fixture": bool(synthetic)}
        reliability = reliability_for(observations, heads, manifest, config)
    events = {key: event for key, event in group_events(manifest, observations).items()
              if event.rows[0].split == "test"}
    train = {label for label in manifest.loc[manifest["split"] == "train", "label"].dropna()
             if image_truth(label) == 1 and label not in config.holdout_species}
    prior = EcologyPrior.load(config)
    cohort = {}
    for event_id, event in events.items():
        truth = {row.label for row in event.rows if image_truth(row.label) == 1}
        usable = {name for name, signal in event.signals.items() if signal.probabilities and signal.state != State.NOISE}
        if len(truth) == 1 and truth <= train and usable == set(MODALITIES):
            cohort[event_id] = (event, next(iter(truth)))
    ablations = {name: [] for name in ("audio_only", "image_only", "fused_equal", "fused_adaptive", "fused_ecology")}
    dropped_scores = []
    dropped = dropout_assignments(list(cohort), config.seed, 0.30, 0.30)
    for event_id, (event, truth) in cohort.items():
        quality, signals = event.quality, event.signals
        adaptive = combine_modalities(signals, quality, config, reliability)
        final, _ = prior.posterior(adaptive.probabilities, event_context(event.rows))
        for name in MODALITIES:
            scores = combine_modalities({name: signals[name]}, quality, config, reliability).probabilities
            ablations[f"{name}_only"].append((truth, scores))
        ablations["fused_equal"].append((truth, combine_modalities(signals, quality, config, equal=True).probabilities))
        ablations["fused_adaptive"].append((truth, adaptive.probabilities))
        ablations["fused_ecology"].append((truth, final))
        retained = {name: signal for name, signal in signals.items() if name != dropped.get(event_id)}
        result = combine_modalities(retained, quality, config, reliability)
        dropped_scores.append((truth, result.probabilities))
    bins = config.classification.ece_bins
    predictions = [event_prediction(event_id, event, reliability, prior, config) for event_id, event in events.items()]
    if not fixture:
        comparisons = []
        for event_id, event in events.items():
            for name, signal in event.signals.items():
                single = event_prediction(event_id, replace(event, signals={name: signal}), reliability, prior, config)
                comparisons.append({"event_id": event_id, "arm": f"{name}_only", "state": single.state.value,
                                    "species": single.species, "confidence": single.confidence,
                                    "top_k": json.dumps([candidate.model_dump() for candidate in single.top_k]),
                                    "explanation": single.explanation})
        if comparisons:
            path = config.paths.outputs / "ablation_per_event.parquet"
            atomic_write(path, lambda temporary: pd.DataFrame(comparisons).to_parquet(temporary, index=False))
    diversity_report(predictions, manifest, config=config, fixture=fixture or None)
    conflicts = {}
    for item in predictions:
        if item.conflict_details is not None:
            details = item.conflict_details.model_dump(mode="json")
            conflicts.setdefault(details["resolution"], []).append({
                "event_id": item.event_id, "state": item.state.value, "species": item.species,
                "confidence": item.confidence, "conflict": item.conflict, **details,
            })
    examples = [group[i] for i in range(5) for group in conflicts.values() if i < len(group)][:5]
    status = "no_paired_test_cohort" if not cohort else "simulated_fixture" if fixture else "measured"
    return {"status": status, "fixture": bool(synthetic), "simulated_scores": fixture,
            "cohort": "same paired, labeled known test events for every ablation",
            "test_events": len(events), "reliability": {name: "fitted" if name in reliability.coefficients else "fallback"
                                                      for name in MODALITIES},
            "ablations": {name: fusion_classification_metrics(scores, bins) for name, scores in ablations.items()},
            "dropout": {**fusion_classification_metrics(dropped_scores, bins),
                        **{f"{name}_removed": list(dropped.values()).count(name) for name in MODALITIES},
                        "both_removed": 0}, "conflict_examples": examples}


def run_fusion_evaluation(config: ProjectConfig, *, fixture: bool = False) -> dict:
    """Save the fusion and ecology acceptance report to the shared metrics file."""
    report = fusion_evaluation(pd.read_parquet(config.paths.manifest), config, fixture=fixture)
    _merge_metrics(config, {"fusion_ecology_fixture" if fixture else "fusion_ecology": report})
    LOG.info("Fusion evaluation %s", report["status"])
    if "ablations" not in report:
        LOG.info("Fusion evaluation reason %s", report["reason"])
        return report
    LOG.info("%-18s %6s %9s %9s %9s", "Ablation", "Events", "Top-1", "Macro F1", "ECE")
    for name, row in report["ablations"].items():
        values = [f"{row[key]:.3f}" if row[key] is not None else "unmeasured"
                  for key in ("accuracy", "macro_f1", "ece")]
        LOG.info("%-18s %6d %9s %9s %9s", name, row["events"], *values)
    LOG.info("Dropout %s", json.dumps(report["dropout"], sort_keys=True))
    for case in report["conflict_examples"]:
        LOG.info("Conflict %s | audio %s, image %s | margin %.3f | %s | %s", case["event_id"],
                 case["audio"]["species"], case["image"]["species"], case["posterior_margin"],
                 case["resolution"], case["species"] or case["state"])
    return report


def binary_noise_metrics(truth: list[int], predicted: list[int]) -> dict[str, Any]:
    """Report both classes on source-disjoint held-out windows."""
    return _binary_metrics(truth, predicted, ["noise", "biological"])


def _binary_metrics(truth: list[int], predicted: list[int], classes: list[str]) -> dict[str, Any]:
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
    extra = {"audio_degradation": degradation} if degradation is not None else {}
    _merge_metrics(config, {"audio_noise": noise, **extra})


def novelty_ranking_metrics(truth: np.ndarray, scores: np.ndarray) -> dict:
    """Measure empirical ROC and best observed recall at or below 5% FPR."""
    valid = np.isfinite(scores)
    truth, scores = truth[valid], scores[valid]
    report = {"auroc": None, "recall_at_5pct_fpr": None, "roc_fpr": None, "roc_threshold": None,
              "scored_known": int((~truth).sum()), "scored_heldout": int(truth.sum())}
    if np.unique(truth).size < 2:
        return report
    fpr, recall, thresholds = roc_curve(truth, scores, drop_intermediate=False)
    candidates = np.flatnonzero(fpr <= 0.05)
    index = candidates[np.argmax(recall[candidates])]
    report.update(auroc=float(roc_auc_score(truth, scores)), recall_at_5pct_fpr=float(recall[index]),
                  roc_fpr=float(fpr[index]), roc_threshold=float(thresholds[index]) if np.isfinite(thresholds[index]) else None)
    return report


def open_set_metrics(
    labels: pd.Series, probabilities: DataFrame, adaptive: DataFrame, baseline: DataFrame,
    heldout_species: set[str],
) -> dict:
    """Measure known-species recognition and compare matched open-set decisions."""
    known = labels.isin(probabilities.columns).to_numpy()
    unknown = labels.isin(heldout_species).to_numpy()
    available = probabilities.notna().all(axis=1).to_numpy()
    predicted = np.full(len(labels), "", dtype=object)
    predicted[available] = probabilities.loc[available].idxmax(axis=1).to_numpy()
    truth = labels.to_numpy()
    tested = known | unknown
    metrics = novelty_ranking_metrics(unknown[tested], adaptive["novelty_score"].to_numpy()[tested])
    comparison = {}
    for name, decisions in (("adaptive", adaptive), ("global", baseline)):
        novel = decisions["state"].eq(State.NOVEL).to_numpy()
        retained = decisions["state"].eq(State.KNOWN).to_numpy()
        comparison[name] = {
            "known_false_positive_rate": float(novel[known].mean()) if known.any() else None,
            "heldout_novel_recall": float(novel[unknown].mean()) if unknown.any() else None,
            "known_correct_accept_rate": float((retained & (predicted == truth))[known].mean()) if known.any() else None,
            "known_ambiguous_rate": float(decisions["state"].eq(State.AMBIGUOUS).to_numpy()[known].mean())
            if known.any() else None,
        }
    return {
        "known_top1_accuracy": float((predicted[known] == truth[known]).mean()) if known.any() else None,
        "known_macro_f1": float(f1_score(truth[known], predicted[known], labels=np.unique(truth[known]),
                                         average="macro", zero_division=0)) if known.any() else None,
        "known_test_samples": int(known.sum()), "heldout_test_samples": int(unknown.sum()),
        "known_with_probabilities": int((known & available).sum()),
        "heldout_with_probabilities": int((unknown & available).sum()),
        "test_noise_gated": int((tested & adaptive["state"].eq(State.NOISE).to_numpy()).sum()),
        "test_without_decision": int((tested & adaptive["state"].isna().to_numpy()).sum()),
        "gate_comparison": comparison, **metrics,
    }


def print_open_set_report(title: str, calibration: dict, metrics: dict) -> None:
    """Print comparable sample counts, calibration, closed-set and open-set metrics."""
    def fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.4f}"

    print(f"\n{title}")
    print_validation_calibration(calibration)
    print(f"  Known test top-1 {fmt(metrics['known_top1_accuracy'])} | macro-F1 {fmt(metrics['known_macro_f1'])} "
          f"(n={metrics['known_test_samples']}, scored={metrics['known_with_probabilities']})")
    print(f"  Novelty AUROC {fmt(metrics['auroc'])} | recall@5%FPR {fmt(metrics['recall_at_5pct_fpr'])} "
          f"(observed FPR {fmt(metrics['roc_fpr'])}, "
          f"scored known/held-out {metrics['scored_known']}/{metrics['scored_heldout']})")
    print("  Gate       Known FPR  Held-out recall  Known correct accept  Known ambiguous")
    for name, scores in metrics["gate_comparison"].items():
        print(f"  {name:<10} {fmt(scores['known_false_positive_rate']):>9}  {fmt(scores['heldout_novel_recall']):>15}  "
              f"{fmt(scores['known_correct_accept_rate']):>20}  {fmt(scores['known_ambiguous_rate']):>15}")


def print_validation_calibration(calibration: dict, prefix: str = "  ") -> None:
    """Report calibration computed on the held-back validation cohort."""
    print(f"{prefix}Validation ECE {calibration['ece_before']:.4f} before, {calibration['ece_after']:.4f} after "
          f"(n={calibration['validation_samples']})")


def print_cluster_report(metrics: dict) -> None:
    """Report discovery results for both representation configurations."""
    print("  Projection    Silhouette      ARI      NMI   Purity    Groups / held-out species")
    for version, result in metrics.items():
        scores = ["n/a" if result[key] is None else f"{result[key]:.3f}" for key in
                  ("silhouette", "ari", "nmi", "purity")]
        print(f"  {version:<14} {scores[0]:>9} {scores[1]:>8} {scores[2]:>8} {scores[3]:>8}"
              f"    {result['heldout_cluster_count']} / {result['heldout_species_count']}")


def publish_holdout_diagnostics(config: ProjectConfig, report: dict) -> Path:
    """Publish the standalone experiment report through the evaluator."""
    path = config.paths.outputs / "holdout_results.json"
    save_json(path, report)
    return path


def publish_adaptation_diagnostics(
    config: ProjectConfig, baseline: dict[str, Prediction], updated: dict[str, Prediction],
    old_truth: dict[str, str], new_events: list[str], promoted: str, metadata: dict,
) -> tuple[dict, DataFrame]:
    """Evaluate promotion on reserved event IDs and publish the adaptation report."""
    def old_accuracy(predictions: dict[str, Prediction]) -> float | None:
        if not old_truth:
            return None
        return sum(bool(predictions[event].top_k and predictions[event].top_k[0].species == label)
                   for event, label in old_truth.items()) / len(old_truth)

    def new_hits(predictions: dict[str, Prediction]) -> int:
        return sum(predictions[event].state == State.KNOWN and predictions[event].species == promoted
                   for event in new_events)

    old_before, old_after = old_accuracy(baseline), old_accuracy(updated)
    before, after = new_hits(baseline), new_hits(updated)
    delta = None if old_before is None else 100 * (old_after - old_before)
    table = pd.DataFrame([
        {"metric": "old_class_top1", "before": old_before, "after": old_after, "samples": len(old_truth)},
        {"metric": "new_class_known", "before": before / len(new_events) if new_events else None,
         "after": after / len(new_events) if new_events else None, "samples": len(new_events)},
    ])
    measurements = table.astype(object).where(table.notna(), None).to_dict(orient="records")
    report = {**metadata, "promoted_species": promoted, "known_after_promotion": after,
              "forgetting_delta_points": delta, "meets_acceptance": after > before and delta is not None and abs(delta) < 2,
              "measurements": measurements}
    atomic_write(config.paths.outputs / "adaptation_before_after.csv", lambda path: table.to_csv(path, index=False))
    save_json(config.paths.outputs / "adaptation_before_after.json", report)
    LOG.info("Known decisions on reserved %s events went from %d to %d of %d", promoted, before, after, len(new_events))
    LOG.info("Old-class top-1 change %s percentage points", "unmeasured" if delta is None else f"{delta:+.2f}")
    LOG.info("\n%s", table.to_string(index=False))
    return report, table


def evaluate_species_head(
    head: SpeciesHead, gate: "OpenSetGate", embeddings: MediaEmbeddings, test: DataFrame, config: ProjectConfig,
) -> tuple[dict, DataFrame]:
    """Evaluate both gates on one fixed test roster and one set of novelty scores."""
    ids = test["id"].tolist()
    probabilities, adaptive = gate.assess(head, embeddings, ids, config)
    baseline = gate.decisions(probabilities, adaptive, embeddings.noise_ids, config, adaptive=False)
    labels = test.set_index("id")["label"]
    metrics = open_set_metrics(labels, probabilities, adaptive, baseline, set(config.holdout_species))
    return metrics, adaptive


def run_open_set_evaluation(config: ProjectConfig) -> dict:
    """Evaluate the persisted heads and gates on the configured test split."""
    from .novelty import load_gate

    manifest = pd.read_parquet(config.paths.manifest)
    report = {}
    for modality in MODALITIES:
        test = species_rows(manifest, modality, "test")
        if test.empty or not (config.paths.models / f"{modality}_head.joblib").is_file():
            continue
        head, gate = load_head(modality, config), load_gate(modality, config)
        embeddings = load_embeddings(modality, manifest, config, ids=test["id"].tolist(),
                                     refit_noise=bool(config.holdout_species))
        metrics, _ = evaluate_species_head(head, gate, embeddings, test, config)
        print_open_set_report(modality, head.calibration, metrics)
        report[modality] = {**metrics, "calibration": head.calibration, "noise_source": embeddings.noise_source}
    if not report:
        raise ValueError("No trained species head with labeled test data. Run the train stage first.")
    _merge_metrics(config, {"species_open_set": report})
    return report


def _merge_metrics(config: ProjectConfig, updates: dict) -> None:
    path = config.paths.outputs / "diagnostics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock", timeout=10):
        current = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        save_json(path, {**current, **updates})


def _is_fixture(row: ManifestRow) -> bool:
    return row.source_dataset.startswith(("fixture:", "stub_"))


def image_empty_metrics(rows: list[ManifestRow], quality: dict[str, dict], config: ProjectConfig) -> dict:
    """Measure the empty-frame head on labeled test images, marking fixture-only results."""
    fixture = all(_is_fixture(row) for row in rows)
    truth, predicted, methods = [], [], set()
    for row in rows:
        label = image_truth(row.label)
        item = quality.get(row.id, {})
        probability = item.get("p_empty")
        if (row.split != "test" or (not fixture and _is_fixture(row)) or label is None
                or probability is None):
            continue
        truth.append(label)
        predicted.append(int(probability < config.vision.empty_threshold))
        methods.add(item["empty_scoring"])
    if not truth:
        return {"status": "unmeasured", "reason": "no_heldout_image_probabilities", "fixture": fixture}
    return {**_binary_metrics(truth, predicted, ["empty", "animal"]),
            "fixture": fixture, "scoring": sorted(methods), "images": len(truth)}


def _image_examples(rows: list[ManifestRow], quality: dict[str, dict], config: ProjectConfig
                    ) -> list[tuple[Image.Image, ManifestRow, int]]:
    real = [row for row in rows if not _is_fixture(row)]
    candidates = [row for row in (real or rows) if row.split == "test" and image_truth(row.label) == 1
                  and quality.get(row.id, {}).get("status") == "ok"]
    generator = np.random.default_rng(config.seed)
    candidates.sort(key=lambda row: row.id)
    generator.shuffle(candidates)
    examples = []
    for row in candidates:
        try:
            image = load_image(ROOT / row.path)
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
        examples.append((image, row, int(generator.integers(0, 2**32))))
        if len(examples) == 30:
            break
    return examples


def image_degradation_metrics(rows: list[ManifestRow], quality: dict[str, dict], config: ProjectConfig,
                              *, quality_only: bool = False) -> dict:
    """Compare quality and CLIP cosine on the same 30 held-out frames and nested masks."""
    examples = _image_examples(rows, quality, config)
    if not examples:
        return {"status": "unmeasured", "reason": "no_heldout_animal_images", "images": 0, "conditions": []}
    reference = np.sort([item["laplacian_variance"] for item in quality.values() if item["status"] == "ok"])
    original = [None if quality_only else load_image_views(row.id, config) for _, row, _ in examples]
    clip_indices = [i for i, vector in enumerate(original) if vector is not None]
    conditions = []
    for kind, level in [("clean", 0), *((kind, level) for kind in ("blur", "occlusion", "brightness")
                                        for level in (1, 2, 3))]:
        samples = [degrade_image(image, kind, level, seed=seed) if level else image for image, _, seed in examples]
        metrics = [pixel_quality(image, config.vision) for image in samples]
        similarities = []
        pairs = {i: original[i][:2] for i in clip_indices} if not level else {}
        if clip_indices and level:
            encoded = encode_images([crop for i in clip_indices for crop in image_views(samples[i])[:2]], config)
            pairs = {i: encoded[2 * j:2 * j + 2] for j, i in enumerate(clip_indices)}
            similarities = [float(np.clip(original[i][0] @ pairs[i][0], -1, 1)) for i in clip_indices]
        if not level:
            similarities = [1.0 for _ in clip_indices]
        visibility = []
        for i, metric in enumerate(metrics):
            if i in pairs:
                value, _ = image_occlusion(metric, *pairs[i], config)
            else:
                value, _ = image_occlusion(metric, None, None, config)
            visibility.append(1 - value)
        conditions.append({
            "kind": kind, "level": level,
            "mean_sharpness": float(np.mean([blur_score(metric["laplacian_variance"], reference) for metric in metrics])),
            "mean_visibility": float(np.mean(visibility)),
            "mean_brightness": float(np.mean([metric["brightness"] for metric in metrics])),
            "mean_clip_cosine": float(np.mean(similarities)) if similarities else None,
        })
    by_kind = {kind: [item for item in conditions if item["kind"] == kind] for kind in ("blur", "occlusion")}
    trends = {}
    for kind, measure in (("blur", "mean_sharpness"), ("occlusion", "mean_visibility")):
        group = by_kind[kind]
        trends[kind] = {measure: bool(np.all(np.diff([item[measure] for item in group]) <= 1e-8)),
                        "mean_clip_cosine": bool(np.all(np.diff([item["mean_clip_cosine"] for item in group]) <= 1e-8))
                        if clip_indices else None}
    return {"status": "measured" if clip_indices else "quality_only", "images": len(examples),
            "embedded_images": len(clip_indices), "fixture": any(_is_fixture(row) for _, row, _ in examples),
            "conditions": conditions, "nonincreasing": trends}


def save_image_examples(rows: list[ManifestRow], quality: dict[str, dict], config: ProjectConfig) -> Path | None:
    """Save the clean, blurred, occluded, and labeled empty camera-frame examples."""
    examples = _image_examples(rows, quality, config)
    empty_row = next((row for row in rows if image_truth(row.label) == 0
                      and quality.get(row.id, {}).get("status") == "ok"), None)
    if not examples or empty_row is None:
        LOG.warning("The image quality figure requires a labeled animal and empty frame")
        return None
    clean, row, _ = examples[0]
    empty = load_image(ROOT / empty_row.path)
    os.environ.setdefault("MPLCONFIGDIR", str(config.paths.cache / "quality" / "mpl"))
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 4, figsize=(11, 3), layout="constrained")
    figure.suptitle("Image quality examples" + (" · synthetic fixture" if _is_fixture(row) else ""))
    samples = (clean, degrade_image(clean, "blur", 3), degrade_image(clean, "occlusion", 3, seed=config.seed), empty)
    for axis, label, image in zip(axes, ("Clean", "Gaussian blur", "40% occlusion", "Labeled empty"), samples):
        axis.imshow(image)
        axis.set_title(label)
        axis.axis("off")
    path = config.paths.figures / "image_quality_examples.png"
    try:
        atomic_write(path, lambda temporary: figure.savefig(temporary, dpi=150))
    finally:
        plt.close(figure)
    return path


def run_image_evaluation(config: ProjectConfig, *, degradation: bool = False, quality_only: bool = False) -> None:
    """Publish image metrics from the manifest and the image quality cache."""
    path = config.paths.cache / "quality" / "image.parquet"
    rows = manifest_images(config)
    table = pq.read_table(path) if path.is_file() else None
    metadata = (table.schema.metadata or {}) if table is not None else {}
    if metadata.get(b"image_manifest_sha256") != image_manifest_digest(rows).encode():
        measure_image_quality(config)
        table = pq.read_table(path)
    quality = {item["id"]: item for item in table.to_pylist()}
    encoder = None if quality_only else image_encoder_id(config)
    current = {key: item for key, item in quality.items() if item["encoder"] == encoder and not quality_only}
    empty = image_empty_metrics(rows, current, config)
    updates = {"image_empty": empty}
    LOG.info("Image empty-vs-animal held-out metrics %s", json.dumps(empty, sort_keys=True))
    if degradation:
        report = image_degradation_metrics(rows, quality, config, quality_only=quality_only)
        updates["image_degradation"] = report
        LOG.info("Image degradation %s on %d images", report["status"], report["images"])
        for item in report["conditions"]:
            cosine = item["mean_clip_cosine"]
            LOG.info("%s %d | sharpness %.3f | visibility %.3f | brightness %.3f | CLIP cosine %s",
                     item["kind"], item["level"], item["mean_sharpness"], item["mean_visibility"],
                     item["mean_brightness"], f"{cosine:.3f}" if cosine is not None else "unmeasured")
        save_image_examples(rows, quality, config)
    _merge_metrics(config, updates)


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


def run_grading(
    config: ProjectConfig, *, inputs: Path | None = None, fast: bool = False, stub: bool = False,
    validate_existing: bool = False,
) -> dict:
    """Run the sole grading report publisher, or validate an existing artifact set."""
    from .benchmark import collect_report
    from .evaluation_figures import publish, validate_report

    outputs = config.paths.outputs
    with FileLock(str(outputs / "metrics.json.lock"), timeout=60):
        if stub and validate_existing and (outputs / "metrics.json").is_file():
            report = validate_report(outputs)
        else:
            report, plots, elapsed = collect_report(config, inputs or outputs, fast=fast, stub=stub)
            publish(report, plots, outputs, elapsed)
    if stub:
        print(f"Validated grading JSON, Markdown and PNG structure in {outputs}")
        return report
    known = report["known_species_recognition"]["fused"]["top_1"]
    headline = (
        ("Known fused accuracy", known),
        ("Novelty AUROC", report["unknown_detection"]["auroc"]),
        ("Novelty recall at 5% FPR", report["unknown_detection"]["recall_at_5pct_fpr"]),
        ("Fused gain over best single modality", report["multimodal_integration"]["fused_gain_over_best_single"]),
        ("Cluster ARI", report["clustering_quality"]["without_ssl"]["ari"]),
        ("Fused calibration ECE", report["noise_and_uncertainty"]["ece"]),
    )
    print(f"Evaluation status {report['system']['status']}")
    print(f"{'Headline metric':<39} {'Mean':>8} {'SD':>8} {'Draws':>6} {'Samples':>8}")
    for label, metric in headline:
        value = "n/a" if metric["value"] is None else f"{metric['value']:.4f}"
        sd = "n/a" if metric.get("std") is None else f"{metric['std']:.4f}"
        print(f"{label:<39} {value:>8} {sd:>8} {metric['n']:>6} {metric['n_samples']:>8}")
    print(f"Wrote grading report and figures to {outputs}")
    return report


def main(*, default_outputs: Path | None = None) -> None:
    """Update modality diagnostics without requiring multimodal predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--adaption-effect", action="store_true")
    mode.add_argument("--vision", action="store_true")
    mode.add_argument("--open-set", action="store_true")
    mode.add_argument("--fusion", action="store_true")
    parser.add_argument("--fixture-scores", action="store_true")
    parser.add_argument("--degradation", action="store_true")
    parser.add_argument("--quality-only", action="store_true")
    parser.add_argument("--no-adaption", action="store_true")
    parser.add_argument("--fast", action="store_true", help="Bound train, calibration, and degradation cohorts")
    parser.add_argument("--stub", action="store_true", help="Validate report files without fitting or scoring")
    parser.add_argument("--manifest", type=Path, help="Override the Biodiscover manifest")
    parser.add_argument("--cache", type=Path, help="Biodiscover cache root containing embeddings and quality")
    parser.add_argument("--inputs", type=Path, help="Directory containing pipeline and adaptation artifacts")
    parser.add_argument("--outputs", type=Path, help="Report and figure destination")
    args = parser.parse_args()
    configure_logging()
    config = get_config()
    if not any((args.adaption_effect, args.vision, args.open_set, args.fusion)):
        inputs = (args.inputs or config.paths.outputs).resolve()
        paths = config.paths.model_copy(update={
            "data": args.manifest.resolve().parent if args.manifest else config.paths.data,
            "manifest_file": args.manifest.resolve() if args.manifest else config.paths.manifest_file,
            "cache": args.cache.resolve() if args.cache else config.paths.cache,
            "outputs": (args.outputs or default_outputs or config.paths.outputs).resolve(),
        })
        config = config.model_copy(update={"paths": paths})
        if args.no_adaption:
            config = config.model_copy(update={"adaption": config.adaption.model_copy(update={"enabled": False})})
        try:
            report = run_grading(config, inputs=inputs, fast=args.fast, stub=args.stub, validate_existing=True)
        except (ValueError, OSError) as exc:
            parser.exit(1, f"{exc}\n")
        status = report["system"]["status"]
        if not args.stub and status in {"missing_manifest", "missing_embeddings", "missing_labeled_test_events"}:
            parser.exit(1, f"Evaluation could not score observations ({status}). Run scripts/prepare_review.py.\n")
        return
    if args.fixture_scores and not args.fusion:
        parser.error("--fixture-scores requires --fusion")
    if args.vision:
        run_image_evaluation(config, degradation=args.degradation, quality_only=args.quality_only)
        return
    if args.degradation or args.quality_only:
        parser.error("--degradation and --quality-only require --vision")
    if args.fusion:
        if args.no_adaption:
            config = config.model_copy(update={"adaption": config.adaption.model_copy(update={"enabled": False})})
        run_fusion_evaluation(config, fixture=args.fixture_scores)
        return
    if args.open_set:
        run_open_set_evaluation(config)
        return
    if args.no_adaption:
        config = config.model_copy(update={"adaption": config.adaption.model_copy(update={"enabled": False})})
    if config.paths.manifest.is_file():
        table = pq.read_table(config.paths.manifest)
        metadata = table.schema.metadata or {}
        effect = (empty_effect("synthetic_manifest") if any(metadata.get(flag) == b"true" for flag in (b"fixture", b"stub"))
                  else adaption_effect(table.to_pandas(), config))
    else:
        effect = empty_effect("missing_manifest")
    manifest_digest = (hashlib.sha256(config.paths.manifest.read_bytes()).hexdigest()
                       if config.paths.manifest.is_file() else None)
    _merge_metrics(config, {"adaption_effect": effect, "adaption_effect_manifest_sha256": manifest_digest})
    LOG.info("Adaption ablation %s", json.dumps(effect, sort_keys=True))


if __name__ == "__main__":
    main()
