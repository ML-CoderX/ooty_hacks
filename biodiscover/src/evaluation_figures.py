"""Publish the grading report, Markdown tables, and fixed-name PNG figures."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from .evaluation_metrics import ARMS, DROPOUT_PERCENTAGES, LEVELS, NOVELTY_FPR, SECTIONS, STATES, score_classes
from .schema import atomic_write, save_json

FIGURES = (
    "confusion_matrix_audio_only", "confusion_matrix_image_only", "confusion_matrix_fused", "confusion_matrix_states",
    "novelty_histogram", "roc_novelty", "ablation_bar", "dropout_curves", "snr_curve", "reliability_diagram",
    "selective_prediction", "cluster_umap",
)
COLORS = ("#24658a", "#be6935", "#548b70", "#80598a", "#6c7782")


def _value(row, key):
    return row.get(key, {}).get("value")


def _empty(axis, text="No measurable data for this figure"):
    axis.text(0.5, 0.5, text, transform=axis.transAxes, ha="center", va="center", color="#586474")


def _matrix(axis, data, labels):
    if not labels or not data.sum():
        _empty(axis)
        return
    image = axis.imshow(data, cmap="Blues")
    axis.figure.colorbar(image, ax=axis, shrink=0.72, label="Test observations")
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    axis.set_yticks(range(len(labels)), labels, fontsize=8)
    axis.set(xlabel="Predicted", ylabel="Reference")
    if len(labels) <= 18:
        for (i, j), count in np.ndenumerate(data):
            color = "white" if count >= 0.55 * data.max() else "#243447"
            axis.text(j, i, str(count), ha="center", va="center", color=color, fontsize=8)


def _draw_figures(metrics: dict, plots: list[dict], folder: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    def save(name, figure):
        try:
            if metrics["system"]["fixture"]:
                figure.text(0.99, 0.008, "Synthetic fixture", ha="right", va="bottom", color="#586474", fontsize=8)
            atomic_write(folder / f"{name}.png", lambda path: figure.savefig(path, dpi=150))
        finally:
            plt.close(figure)

    for mode in ("audio_only", "image_only", "fused"):
        figure, axis = plt.subplots(figsize=(7, 5), layout="constrained")
        rows = [item for draw in plots for item in draw["classification"][mode]]
        matrix = score_classes(rows)["confusion_matrix"].value
        if matrix:
            _matrix(axis, np.asarray(matrix["counts"]), matrix["labels"])
        else:
            _empty(axis)
        axis.set_title(f"Known species · {mode.replace('_', ' ')}")
        save(f"confusion_matrix_{mode}", figure)
    figure, axis = plt.subplots(figsize=(6, 5), layout="constrained")
    raw = _value(metrics["unknown_detection"], "four_state_confusion_matrix")
    if raw is None:
        _empty(axis)
    else:
        data = np.asarray(raw)
        _matrix(axis, data.sum(axis=0) if data.ndim == 3 else data, STATES)
    axis.set_title("Four-state open-set confusion")
    save("confusion_matrix_states", figure)

    figure, axis = plt.subplots(figsize=(6.5, 4), layout="constrained")
    cases = [item for draw in plots for item in draw["novelty"]]
    for flag, name, color in zip((False, True), ("Known", "Held out"), COLORS):
        values = np.asarray([score for novel, score in cases if novel == flag])
        if len(values):
            axis.hist(values, bins=np.linspace(0, 1, 26), weights=np.full(len(values), 1.0 / len(values)),
                      color=color, alpha=0.63, label=name)
    cutoffs = [_value(draw["scores"]["validation_fixed_5pct"], "validation_cutoff")
               for draw in metrics["unknown_detection"]["holdout_draws"]]
    for index, cutoff in enumerate([value for value in cutoffs if value is not None]):
        axis.axvline(cutoff, color="#343c46", linestyle="--", alpha=0.6,
                     label="Validation cutoffs" if index == 0 else None)
    if cases:
        axis.legend()
    else:
        _empty(axis)
    axis.set(title="Novelty score by reference class", xlabel="Novelty", ylabel="Fraction per group", xlim=(0, 1))
    save("novelty_histogram", figure)

    figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
    for i, draw in enumerate(plots, 1):
        if draw["roc"]:
            axis.step(draw["roc"]["fpr"], draw["roc"]["tpr"], where="post", label=f"Draw {i}")
    axis.plot([0, 1], [0, 1], color="#9eabb5", linewidth=1, linestyle=":")
    axis.axvline(NOVELTY_FPR, color="#56687a", linewidth=1, linestyle="--")
    if any(draw["roc"] for draw in plots):
        axis.legend(loc="lower right")
    else:
        _empty(axis)
    axis.set(title="Held-out novelty ROC", xlabel="Known false-positive rate", ylabel="Hidden-species recall",
             xlim=(0, 1), ylim=(0, 1.03))
    save("roc_novelty", figure)

    figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    ablations = [metrics["multimodal_integration"]["ablations"][arm]["top_1"] for arm in ARMS]
    for i, metric in enumerate(ablations):
        value = metric["value"]
        if value is not None:
            axis.bar(i, value, yerr=metric.get("std") or 0.0, capsize=3, color=COLORS[i])
        else:
            axis.text(i, 0.04, "n/a", ha="center")
    axis.set_xticks(range(len(ARMS)), [arm.replace("_", " ") for arm in ARMS], rotation=18, ha="right")
    axis.set(title="Fusion ablation on paired test events", ylabel="Top-1 accuracy", ylim=(0, 1.12))
    save("ablation_bar", figure)

    figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
    percentages = DROPOUT_PERCENTAGES
    for name, color in zip(("audio", "image"), COLORS):
        values = [_value(metrics["multimodal_integration"]["dropout"][f"drop_{name}_{percent}"], "top_1")
                  for percent in percentages]
        if any(value is not None for value in values):
            axis.plot(percentages, values, marker="o", label=f"Remove {name}", color=color)
    if axis.lines:
        axis.legend()
    else:
        _empty(axis)
    axis.set(title="Missing-modality robustness", xlabel="Paired test events with modality removed (%)",
             ylabel="Top-1 accuracy", xticks=percentages, ylim=(0, 1.04))
    save("dropout_curves", figure)

    figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True, layout="constrained")
    for axis, (kind, levels) in zip(axes, LEVELS.items()):
        rows = metrics["noise_and_uncertainty"]["degradation"][kind]
        for field, label, color in zip(("top_1", "macro_f1"), ("Top-1", "Macro F1"), COLORS):
            values = [_value(rows[level], field) for level in levels]
            if any(value is not None for value in values):
                axis.plot(levels, values, marker="o", color=color, label=label)
        if axis.lines:
            axis.legend(fontsize=8)
        else:
            _empty(axis, "No compatible raw-media scores")
        axis.set(title=kind.replace("_", " ").title(), xlabel="Injected dB" if kind == "audio_snr" else "Severity")
    axes[0].set(ylabel="Known-species performance", ylim=(0, 1.05))
    save("snr_curve", figure)

    for name in ("reliability_diagram", "selective_prediction"):
        figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
        reliability = name == "reliability_diagram"
        for i, draw in enumerate(plots, 1):
            data = draw["reliability"]
            if data and (reliability or data.get("curve")):
                if reliability:
                    axis.plot(data["confidence"], data["accuracy"], "o-", label=f"Draw {i}")
                else:
                    axis.step(data["curve"]["coverage"], data["curve"]["accuracy"], where="post", label=f"Draw {i}")
        if axis.lines:
            axis.legend()
        else:
            _empty(axis)
        if reliability:
            axis.plot([0, 1], [0, 1], color="#909da7", linestyle=":", linewidth=1)
        axis.set(title="Confidence calibration" if reliability else "Accuracy when abstaining",
                 xlabel="Mean confidence" if reliability else "Coverage", ylabel="Accuracy", xlim=(0, 1), ylim=(0, 1.04))
        save(name, figure)

    coordinates = [(number, draw["coordinates"]) for number, draw in enumerate(plots, 1)
                   if draw["coordinates"] is not None]
    figure, axes = plt.subplots(1, max(1, len(coordinates)), figsize=(5 * max(1, len(coordinates)), 4),
                               squeeze=False, layout="constrained")
    for axis, (index, points) in zip(axes.flat, coordinates):
        for cluster, rows in points.dropna(subset=["x", "y"]).groupby("cluster_id"):
            axis.scatter(rows["x"], rows["y"], s=10, alpha=0.68,
                         color="#b8c1c7" if cluster == -1 else plt.get_cmap("tab20")(int(cluster) % 20))
        axis.set(title=f"Holdout draw {index}", xlabel="UMAP 1", ylabel="UMAP 2")
    if not coordinates:
        _empty(axes[0, 0])
    figure.suptitle("Discovery clusters and unassigned events")
    save("cluster_umap", figure)


def _format(value):
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "pass" if value else "fail"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value).replace("|", "\\|")


def metrics_markdown(report: dict) -> str:
    """Render review-ready, sectioned tables with explicit support."""
    status = report["system"]["status"]
    lines = ["# Biodiscover evaluation", "", f"Evaluation mode **{status}**.",
             "Values summarize independent holdout draws when available. Standard deviations use the sample definition.",
             "Sample counts sum test appearances across draws. Null values indicate unavailable measurements.", ""]
    headings = ("Known-species recognition", "Unknown detection", "Multimodal integration", "Noise and uncertainty",
                "Clustering quality", "Explainability", "System", "Adaptation")

    def flatten(node, path=()):
        if not isinstance(node, dict):
            return
        if "n_samples" in node and "value" in node:
            if not isinstance(node["value"], (dict, list)):
                yield " · ".join(key.replace("_", " ") for key in path), node
            return
        for name, item in node.items():
            yield from flatten(item, (*path, name))

    for heading, section in zip(headings, SECTIONS):
        lines.extend([f"## {heading}", ""])
        data = report[section]
        if section == "multimodal_integration":
            lines.extend(["| Ablation | Top-1 | Top-1 SD | Macro F1 | Balanced accuracy | Draws | Samples |",
                          "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
            for arm in ARMS:
                row = data["ablations"][arm]
                accuracy = row["top_1"]
                lines.append(f"| {arm.replace('_', ' ')} | {_format(accuracy['value'])} | {_format(accuracy['std'])} | "
                             f"{_format(row['macro_f1']['value'])} | {_format(row['balanced_accuracy']['value'])} | "
                             f"{accuracy['n']} | {accuracy['n_samples']} |")
            lines.append("")
            data = {key: value for key, value in data.items() if key != "ablations"}
        lines.extend(["| Metric | Value | SD | Draws | Samples | Split |",
                      "| --- | ---: | ---: | ---: | ---: | --- |"])
        for name, item in flatten(data):
            lines.append(f"| {name} | {_format(item['value'])} | {_format(item.get('std'))} | "
                         f"{item['n']} | {item['n_samples']} | {item['split']} |")
        lines.append("")
    links = [f"[{name.replace('_', ' ')}](figures/{name}.png)" for name in FIGURES]
    lines.extend(["## Figures", "", " · ".join(links), ""])
    return "\n".join(lines)


def validate_report(outputs: Path) -> dict:
    """Check the canonical section order, metadata envelopes and all PNG containers."""
    report = json.loads((outputs / "metrics.json").read_text(encoding="utf-8"))
    if tuple(report) != SECTIONS or any(not isinstance(report[key], dict) for key in SECTIONS):
        raise ValueError("Metrics report must contain the seven grading sections and adaptation")

    required = (
        [f"known_species_recognition.{mode}.{key}" for mode in ("audio_only", "image_only", "fused")
         for key in ("top_1", "top_5", "macro_f1", "balanced_accuracy", "confusion_matrix")]
        + [f"unknown_detection.{key}" for key in
           ("auroc", "aupr", "recall_at_5pct_fpr", "precision_at_5pct_fpr", "four_state_confusion_matrix")]
        + [f"multimodal_integration.ablations.{arm}.top_1" for arm in ARMS]
        + [f"multimodal_integration.dropout.drop_{modality}_{percent}.top_1"
           for modality in ("audio", "image") for percent in DROPOUT_PERCENTAGES]
        + [f"noise_and_uncertainty.degradation.{kind}.{level}.macro_f1"
           for kind, levels in LEVELS.items() for level in levels]
        + ["noise_and_uncertainty.ece", "noise_and_uncertainty.confidence_error_auroc",
           "noise_and_uncertainty.selective_prediction",
           "clustering_quality.without_ssl.ari", "clustering_quality.with_ssl.ari",
           "clustering_quality.injected_artifact_caught", "explainability.consistency_pass_rate",
           "explainability.investigation_queue.hidden_share_top_50", "system.events_processed",
           "system.reproducibility_check", "adaptation.forgetting_delta_points", "adaptation.new_class_accuracy_after"]
    )
    for dotted in required:
        node = report
        for key in dotted.split("."):
            node = node.get(key, {}) if isinstance(node, dict) else {}
        if not isinstance(node, dict) or "value" not in node:
            raise ValueError(f"Metrics report is missing {dotted}")

    def check(node):
        if isinstance(node, list):
            for item in node:
                check(item)
        elif isinstance(node, dict):
            if "value" in node and ("n_samples" in node or not isinstance(node["value"], dict)):
                if (not {"n_samples", "split", "seed", "timestamp", "n"} <= node.keys()
                        or any(type(node[key]) is not int or node[key] < 0 for key in ("n_samples", "seed", "n"))
                        or not isinstance(node["split"], str) or not node["split"]):
                    raise ValueError("Metric is missing sample or provenance metadata")
                if not isinstance(node["timestamp"], str) or datetime.fromisoformat(node["timestamp"]).tzinfo is None:
                    raise ValueError("Metric timestamps must include a timezone")
            else:
                for value in node.values():
                    check(value)

    check(report)
    markdown = (outputs / "metrics.md").read_text(encoding="utf-8")
    if not markdown.startswith("# Biodiscover evaluation") or "| Metric | Value |" not in markdown:
        raise ValueError("The metrics Markdown tables are missing")
    for name in FIGURES:
        with Image.open(outputs / "figures" / f"{name}.png") as image:
            if image.format != "PNG" or min(image.size) < 10 or abs(image.info.get("dpi", (0, 0))[0] - 150) > 1:
                raise ValueError(f"Invalid PNG or resolution for {name}")
            image.verify()
    return report


def publish(report: dict, plots: list[dict], outputs: Path, evaluation_time: float) -> None:
    """Write and verify exactly one canonical report and its companion figures."""
    start = perf_counter()
    _draw_figures(report, plots, outputs / "figures")
    if report["system"]["status"] != "stub":
        fingerprint = report["system"]["score_fingerprint"]
        runtime_path = outputs / ".evaluation_runtime.json"
        timings = json.loads(runtime_path.read_text(encoding="utf-8")) if runtime_path.is_file() else {}
        metrics = report["system"]["wall_clock_seconds_per_stage"]
        elapsed = round(evaluation_time + perf_counter() - start, 6)
        saved = timings.get(fingerprint)
        if not isinstance(saved, dict):
            first = {name: metric["value"] for name, metric in metrics.items()}
            first["evaluate"] = saved if isinstance(saved, (int, float)) else elapsed
        else:
            first = saved["first"]
        latest = {name: metric["value"] for name, metric in metrics.items()}
        latest["evaluate"] = elapsed
        timings[fingerprint] = {"first": first, "latest": latest}
        save_json(runtime_path, timings)
        for name, metric in metrics.items():
            seconds = first.get(name)
            metric.update(value=seconds, mean=seconds, n_samples=int(seconds is not None), n=int(seconds is not None))
        report["system"]["evaluation_runtime_basis"] = "First recorded stage timings for this score fingerprint"
    atomic_write(outputs / "metrics.md", lambda temporary: temporary.write_text(metrics_markdown(report), encoding="utf-8"))
    save_json(outputs / "metrics.json", report)
    validate_report(outputs)
