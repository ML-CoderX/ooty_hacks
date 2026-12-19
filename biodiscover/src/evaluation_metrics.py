"""Pure scoring and aggregation for the seven-criterion evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)

SECTIONS = (
    "known_species_recognition", "unknown_detection", "multimodal_integration", "noise_and_uncertainty",
    "clustering_quality", "explainability", "system", "adaptation",
)
STATES = ["known", "novel", "noise", "ambiguous"]
ARMS = ("audio_only", "image_only", "fused_equal", "fused_adaptive", "fused_ecological_prior")
DROPOUT_PERCENTAGES = (0, 15, 30, 50)
NOVELTY_FPR = 0.05
LEVELS = {"audio_snr": ("clean", "20", "10", "5"), "image_blur": ("clean", "1", "2", "3"),
          "image_occlusion": ("clean", "1", "2", "3")}


@dataclass(frozen=True)
class Sample:
    value: Any
    n: int
    split: str = "test"
    reason: str | None = None


def sample(value: Any, n: int, split: str = "test", reason: str | None = None) -> Sample:
    return Sample(value, int(n), split, reason)


def rate(values: list[bool], split: str = "test") -> Sample:
    return sample(float(np.mean(values)) if values else None, len(values), split)


def score_classes(samples: list[tuple[str, dict[str, float]]]) -> dict:
    """Score the original test roster, counting missing probability rows as misses."""
    truth = [label for label, _ in samples]
    ranked = [sorted(scores, key=lambda name: (-scores[name], name)) for _, scores in samples]
    predicted = [order[0] if order else "__abstained__" for order in ranked]
    classes = sorted(set(truth))
    n = len(samples)
    recall = {label: float(np.mean([predicted[i] == label for i, actual in enumerate(truth) if actual == label]))
              for label in classes}
    f1 = f1_score(truth, predicted, labels=classes, average=None, zero_division=0) if truth else []
    matrix_labels = sorted(set(truth) | set(predicted))
    matrix = confusion_matrix(truth, predicted, labels=matrix_labels).tolist() if matrix_labels else []
    return {
        "top_1": rate([guess == label for guess, label in zip(predicted, truth)]),
        "top_5": rate([label in order[:5] for order, label in zip(ranked, truth)]),
        "macro_f1": sample(float(np.mean(f1)) if n else None, n),
        "macro_accuracy": sample(float(np.mean(list(recall.values()))) if n else None, n),
        "balanced_accuracy": sample(float(np.mean(list(recall.values()))) if n else None, n),
        "per_class_f1": {label: sample(float(value), truth.count(label)) for label, value in zip(classes, f1)},
        "per_class_recall": {label: sample(value, truth.count(label)) for label, value in recall.items()},
        "confusion_matrix": sample({"labels": matrix_labels, "counts": matrix} if n else None, n),
        "probability_coverage": rate([bool(row) for row in ranked]),
    }


def rank_novelty(labels: list[bool], scores: list[float]) -> tuple[dict, dict]:
    """Describe the empirical test ROC without using its thresholds for deployment."""
    n = len(labels)
    empty = {key: sample(None, n) for key in ("auroc", "aupr", "recall_at_5pct_fpr", "precision_at_5pct_fpr",
                                              "observed_fpr", "scored_known", "scored_hidden")}
    empty["scored_known"] = sample(n - sum(labels), n)
    empty["scored_hidden"] = sample(sum(labels), n)
    if len(set(labels)) < 2:
        return empty, {}
    false_positive, true_positive, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    allowed = np.flatnonzero(false_positive <= NOVELTY_FPR)
    best = allowed[np.argmax(true_positive[allowed])]
    called = np.asarray(scores) >= thresholds[best]
    precision = float(np.asarray(labels)[called].mean()) if called.any() else None
    empty.update(auroc=sample(float(roc_auc_score(labels, scores)), n),
                 aupr=sample(float(average_precision_score(labels, scores)), n),
                 recall_at_5pct_fpr=sample(float(true_positive[best]), sum(labels)),
                 precision_at_5pct_fpr=sample(precision, called.sum()),
                 observed_fpr=sample(float(false_positive[best]), n - sum(labels)))
    return empty, {"fpr": false_positive, "tpr": true_positive}


def selective(cases: list[tuple[float, bool]], population: int) -> dict | None:
    """Measure accuracy at each confidence cutoff against the full test roster."""
    n = len(cases)
    if not n:
        return None
    scores, inputs = np.asarray(cases).T
    order = np.argsort(-scores, kind="stable")
    # Keep confidence ties together so every coverage point can be reproduced by a cutoff.
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), n - 1]
    coverage = (ends + 1) / population
    accuracy = np.cumsum(inputs[order])[ends] / (ends + 1)
    return {"coverage": coverage.tolist(), "accuracy": accuracy.tolist(), "threshold": scores[order][ends].tolist()}


def calibration(cases: list[tuple[float, bool]], bins: int) -> tuple[dict, dict]:
    n = len(cases)
    if not n:
        return {"ece": sample(None, 0), "confidence_error_auroc": sample(None, 0),
                "selective_prediction": sample(None, 0)}, {}
    scores, inputs = np.asarray(cases).T
    groups = np.minimum((scores * bins).astype(int), bins - 1)
    counts = np.bincount(groups, minlength=bins)
    active = counts > 0
    confidence = np.bincount(groups, weights=scores, minlength=bins)[active] / counts[active]
    correct = np.bincount(groups, weights=inputs, minlength=bins)[active] / counts[active]
    ece = float(np.dot(np.abs(confidence - correct), counts[active]) / n)
    error_auc = float(roc_auc_score(1 - inputs, 1 - scores)) if len(set(inputs)) > 1 else None
    curve = selective(cases, n)
    return {"ece": sample(ece, n), "confidence_error_auroc": sample(error_auc, n),
            "selective_prediction": sample(curve, n)}, {"confidence": confidence, "accuracy": correct,
                                                        "support": counts[active], "curve": curve}


def score_noise(cases: list[tuple[bool, bool]]) -> dict:
    if not cases:
        return {"confusion_matrix": sample(None, 0),
                **{name: {metric: sample(None, 0) for metric in ("precision", "recall", "f1")}
                   for name in ("noise", "biological")}}
    truth = [a for a, _ in cases]
    predicted = [b for _, b in cases]
    matrix = confusion_matrix(truth, predicted, labels=[False, True]).tolist() if cases else None
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=[False, True], zero_division=0)
    return {"confusion_matrix": sample(matrix, len(cases)),
            **{name: {"precision": sample(float(precision[i]) if support[i] or any(p == bool(i) for p in predicted)
                                          else None, sum(p == bool(i) for p in predicted)),
                      "recall": sample(float(recall[i]) if support[i] else None, support[i]),
                      "f1": sample(float(f1[i]) if support[i] else None, support[i])}
               for i, name in enumerate(("noise", "biological"))}}


def score_truth(truth: dict, predictions: dict[str, str]) -> list[list[int]] | None:
    expected = [ground[0] for event, ground in truth.items() if event in predictions]
    observed = [predictions[event] for event in truth if event in predictions]
    return confusion_matrix(expected, observed, labels=STATES).tolist() if observed else None


def aggregate(draws: list[dict], seed: int, timestamp: str) -> dict:
    """Combine available draws without replacing failed or unsupported metrics with zeros."""
    def visit(items):
        example = items[0]
        if isinstance(example, dict):
            return {key: visit([item[key] for item in items if key in item])
                    for key in dict.fromkeys(key for item in items for key in item)}
        valid = [item for item in items if item.value is not None]
        values = [item.value for item in valid]
        numeric = bool(values) and all(isinstance(value, (float, int)) and not isinstance(value, bool) for value in values)
        reasons = list(dict.fromkeys(item.reason for item in items if item.reason))
        result = {"value": float(np.mean(values)) if numeric else
                  values[0] if len(values) == 1 else values or None,
                  "n_samples": sum(item.n for item in items), "split": example.split, "seed": seed,
                  "timestamp": timestamp, "n": len(valid)}
        if numeric or not values:
            result.update(mean=result["value"], std=float(np.std(values, ddof=1)) if numeric and len(values) > 1 else None)
        if reasons:
            result["reasons"] = reasons
        return result

    return visit(draws)
