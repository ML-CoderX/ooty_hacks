"""Benchmark unseen demo species using fixed test splits and validation-only tuning."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from random import Random
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.classify import (MODALITIES, MediaEmbeddings, fit_species_head, fitting_splits, load_embeddings,
                          predict_events, species_rows)
from src.cluster import discover
from src.config import NoveltySettings, ProjectConfig, get_config
from src.evaluate import evaluate_species_head, print_open_set_report
from src.novelty import GateThresholds, fit_open_set_gate
from src.schema import Modality, atomic_write, save_json

TARGET_AUROC = 0.85


def draw_pairs(manifest: pd.DataFrame, config: ProjectConfig) -> list[tuple[str, str]]:
    """Choose reproducible pairs with test support and enough known training classes."""
    test = {modality: set(species_rows(manifest, modality, "test")["label"]) for modality in MODALITIES}
    if config.holdout_species:
        pair = tuple(sorted(set(config.holdout_species)))
        if len(pair) != 2 or not set(pair) <= set.union(*test.values()):
            raise ValueError("holdout_species must name two species with test examples")
        return [pair]
    train = {modality: set(species_rows(manifest, modality, "train")["label"]) for modality in MODALITIES}
    val = {modality: set(species_rows(manifest, modality, "val")["label"]) for modality in MODALITIES}
    eligible = set.union(*(test[modality] & train[modality] for modality in MODALITIES))
    buckets: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for pair in combinations(sorted(eligible), 2):
        held = set(pair)
        counts = []
        for modality in MODALITIES:
            known = train[modality] - held
            if len(known) >= 2 and known & val[modality] and known & test[modality]:
                counts.append(len(held & test[modality]))
        if any(counts):
            support = (sum(count > 0 for count in counts), sum(counts))
            buckets.setdefault(support, []).append(pair)
    rng = Random(config.seed)
    draws = []
    for support in sorted(buckets, reverse=True):
        rng.shuffle(buckets[support])
        draws.extend(buckets[support])
    if len(draws) < 3:
        raise ValueError("The holdout experiment needs three eligible pairs and at least two known train species per draw")
    return draws[:3]


def tune_novelty(
    modality: Modality, train: pd.DataFrame, val: pd.DataFrame, embeddings: MediaEmbeddings,
    config: ProjectConfig,
) -> tuple[NoveltySettings, dict]:
    """Rank a small settings grid on disjoint pseudo-unknown validation classes."""
    train = train.loc[train["id"].isin(embeddings.vectors)]
    val = val.loc[val["id"].isin(embeddings.vectors) & val["label"].isin(train["label"])].sort_values("id")
    eligible = sorted(val.groupby("label")["event_id"].nunique().loc[lambda count: count >= 2].index)
    base = config.novelty
    if len(eligible) < 3:
        return base, {"status": "unmeasured", "reason": "need_three_classes_with_multiple_validation_records"}
    rank_cap = min(len(train) - 1, embeddings.vectors[train["id"].iloc[0]].shape[1], base.pca_dims)
    candidates = [
        base, base.model_copy(update={"pca_dims": max(1, rank_cap // 4)}),
        base.model_copy(update={"k": max(1, base.k // 2)}),
        base.model_copy(update={"weights": (0.5, 0.5, 0.0)}),
        base.model_copy(update={"weights": (0.25, 0.25, 0.5)}),
    ]
    candidates = list({(item.pca_dims, item.k, item.weights): item for item in candidates}.values())
    shadows = Random(config.seed).sample(eligible, 2)
    scores: list[list[float]] = [[] for _ in candidates]
    for shadow in shadows:
        held_events = set(train.loc[train["label"] == shadow, "event_id"]) | set(
            val.loc[val["label"] == shadow, "event_id"])
        pseudo_train = train.loc[~train["event_id"].isin(held_events)]
        known_val = val.loc[~val["event_id"].isin(held_events) & val["label"].isin(pseudo_train["label"])]
        events = known_val[["event_id", "label"]].drop_duplicates()
        calibrate = known_val["event_id"].isin(events.loc[events.groupby("label").cumcount() % 3 == 0, "event_id"])
        calibration = known_val.loc[calibrate]
        evaluation = pd.concat((known_val.loc[~calibrate], val.loc[val["label"] == shadow]))
        truth = evaluation["label"].eq(shadow).to_numpy()
        if pseudo_train["label"].nunique() < 2 or calibration.empty or truth.all():
            return base, {"status": "unmeasured", "reason": "insufficient_event_disjoint_validation_support"}
        head = fit_species_head(modality, pseudo_train, calibration, embeddings, config)
        probabilities = head.probabilities(embeddings, evaluation["id"].tolist())
        for index, settings in enumerate(candidates):
            tuned = config.model_copy(update={"novelty": settings})
            gate = fit_open_set_gate(head, pseudo_train, calibration, embeddings, tuned)
            novelty = gate.model.score(embeddings, probabilities)["novelty_score"]
            scores[index].append(float(roc_auc_score(truth, novelty)))
    means = [float(np.mean(item)) for item in scores]
    best = int(np.argmax(means))
    return candidates[best], {
        "status": "measured", "pseudo_unknown_species": shadows,
        "candidates": [{**settings.model_dump(mode="json"), "validation_auroc": score}
                       for settings, score in zip(candidates, means)],
        "selected_validation_auroc": means[best],
    }


def draw_histograms(
    panels: list[tuple[str, np.ndarray, np.ndarray, GateThresholds]], path: Path, fixture: bool,
) -> None:
    """Plot known and withheld scores for each draw with both gate thresholds."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    columns = min(len(panels), 2)
    rows = (len(panels) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(6 * columns, 3.4 * rows), squeeze=False,
                                layout="constrained", sharex=True)
    for axis, (title, known, heldout, thresholds) in zip(axes.flat, panels):
        bins = np.linspace(0, 1, 26)
        for values, label, color in ((known, "Known", "#17618a"), (heldout, "Held out", "#c45f26")):
            if len(values):
                axis.hist(values, bins=bins, weights=np.full(len(values), 1 / len(values)),
                          alpha=0.58, label=label, color=color)
        axis.axvline(thresholds.global_threshold, color="#282b32", linestyle="--", label="Global threshold")
        distinct = sorted({entry.threshold for entry in thresholds.per_class.values() if not entry.low_support})
        for index, cutoff in enumerate(distinct):
            axis.axvline(cutoff, color="#624792", linewidth=1, alpha=0.75,
                         label="Class thresholds" if index == 0 else None)
        axis.set(title=title, xlim=(0, 1), xlabel="Novelty score", ylabel="Fraction per group")
        axis.legend(loc="upper left", fontsize="small")
    for axis in list(axes.flat)[len(panels):]:
        axis.set_visible(False)
    figure.suptitle("Novelty by held-out species" + (" (synthetic fixture)" if fixture else ""))
    try:
        atomic_write(path, lambda temporary: figure.savefig(temporary, dpi=160))
    finally:
        plt.close(figure)


def hidden_event_labels(manifest: pd.DataFrame, species: list[str] | tuple[str, ...]) -> dict[str, str]:
    """Use truth only for evaluation or to simulate a reviewer's identification."""
    labels = manifest.loc[manifest["label"].isin(species), ["event_id", "label"]].drop_duplicates()
    labels = labels.loc[~labels["event_id"].duplicated(keep=False)]
    return labels.set_index("event_id")["label"].to_dict()


def fit_draw_model(
    modality: Modality, manifest: pd.DataFrame, config: ProjectConfig, embeddings: MediaEmbeddings,
    *, fast: bool = False,
):
    """Fit a held-out draw head and gate, sharing the same validation-only tuning in both demos."""
    train, val = fitting_splits(manifest, modality, config)
    if fast:
        def bounded(rows: pd.DataFrame, limit: int) -> pd.DataFrame:
            groups = rows[["label", "event_id"]].drop_duplicates().sort_values("event_id")
            selected = groups.sample(frac=1, random_state=config.seed).groupby("label").head(limit)["event_id"]
            return rows.loc[rows["event_id"].isin(selected)]

        train, val = bounded(train, 24), bounded(val, 12)
    cached = embeddings.subset([*train["id"], *val["id"]])
    cached_labels = set(train.loc[train["id"].isin(cached.vectors), "label"])
    if len(cached_labels) < 2 or not (val["id"].isin(cached.vectors) & val["label"].isin(cached_labels)).any():
        return None
    with threadpool_limits(limits=2):
        settings, tuning = ((config.novelty, {"status": "fixed_fast_settings"}) if fast
                            else tune_novelty(modality, train, val, cached, config))
        tuned = config.model_copy(update={"novelty": settings})
        head = fit_species_head(modality, train, val, cached, tuned)
        gate = fit_open_set_gate(head, train, val, cached, tuned)
    return head, gate, tuning, tuned


def print_cluster_report(metrics: dict) -> None:
    print("  Projection    Silhouette      ARI      NMI   Purity    Groups / held-out species")
    for version, result in metrics.items():
        scores = ["n/a" if result[key] is None else f"{result[key]:.3f}" for key in ("silhouette", "ari", "nmi", "purity")]
        print(f"  {version:<14} {scores[0]:>9} {scores[1]:>8} {scores[2]:>8} {scores[3]:>8}"
              f"    {result['heldout_cluster_count']} / {result['heldout_species_count']}")


def run_experiment(config: ProjectConfig) -> dict:
    """Retrain for each draw and publish metrics and plots without replacing deployed models."""
    if not config.paths.manifest.is_file():
        raise FileNotFoundError("Missing demo manifest. Build it with python -m src.ingest.build --dataset demo")
    manifest = pd.read_parquet(config.paths.manifest)
    fixture = bool(manifest["source_dataset"].str.startswith(("fixture:", "stub_")).any())
    report = {"seed": config.seed, "target_auroc": TARGET_AUROC, "fixture": fixture, "draws": []}
    panels = []
    for number, pair in enumerate(draw_pairs(manifest, config), 1):
        draw_config = config.model_copy(update={"holdout_species": list(pair)})
        draw = {"draw": number, "heldout_species": list(pair), "modalities": {}}
        fitted = {}
        print(f"\nDraw {number} holds out {', '.join(pair)}" + (" (synthetic fixture)" if fixture else ""))
        for modality in MODALITIES:
            train, val = fitting_splits(manifest, modality, draw_config)
            test = species_rows(manifest, modality, "test")
            if train.empty and test.empty:
                continue
            embeddings = load_embeddings(modality, manifest, draw_config, refit_noise=True)
            model = fit_draw_model(modality, manifest, draw_config, embeddings)
            if model is None:
                reason = "insufficient cached train or validation embeddings"
                draw["modalities"][modality] = {"status": "unmeasured", "reason": reason}
                print(f"  {modality} unmeasured ({reason})")
                continue
            head, gate, tuning, tuned_config = model
            settings = tuned_config.novelty
            fitted[modality] = (head, gate, embeddings)
            with threadpool_limits(limits=2):
                metrics, decisions = evaluate_species_head(head, gate, embeddings.subset(test["id"].tolist()),
                                                           test, tuned_config)
            title = f"Draw {number} · {modality}"
            print_open_set_report(title, head.calibration, metrics)
            auroc = metrics["auroc"]
            if auroc is not None and auroc <= TARGET_AUROC:
                print(f"  AUROC target missed after validation tuning "
                      f"(PCA={gate.model.pca.n_components_}, k={gate.model.k}, weights={settings.weights})")
            draw["modalities"][modality] = {
                "status": "measured" if auroc is not None else "unmeasured",
                "meets_auroc_target": auroc > TARGET_AUROC if auroc is not None else None,
                "calibration": head.calibration, "settings": settings.model_dump(mode="json"),
                "effective_pca_dims": int(gate.model.pca.n_components_), "effective_k": gate.model.k,
                "known_classes": head.classes, "validation_tuning": tuning, "noise_source": embeddings.noise_source,
                "thresholds": asdict(gate.thresholds), **metrics,
            }
            scores = decisions["novelty_score"].to_numpy()
            known = scores[test["label"].isin(head.classes) & np.isfinite(scores)]
            heldout = scores[test["label"].isin(pair) & np.isfinite(scores)]
            if len(known) or len(heldout):
                panels.append((title, known, heldout, gate.thresholds))
        if fitted:
            predictions = predict_events(manifest, draw_config, fitted=fitted)
            hidden = hidden_event_labels(manifest.loc[manifest["split"].eq("test")], pair)
            result = discover(predictions, manifest, draw_config,
                              embeddings={modality: model[2] for modality, model in fitted.items()},
                              hidden_labels=hidden, compare_ssl=True)
            draw["clustering"] = result.metrics
            print_cluster_report(result.metrics)
        report["draws"].append(draw)
    if not panels:
        raise ValueError("No test novelty scores. Generate cached demo embeddings with python -m src.pipeline --stage embed")
    result_path = config.paths.outputs / "holdout_results.json"
    plot_path = config.paths.outputs / "holdout_experiment" / "figures" / "novelty_histogram.png"
    draw_histograms(panels, plot_path, fixture)
    save_json(result_path, report)
    print(f"\nWrote {result_path} and {plot_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        run_experiment(get_config())
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
