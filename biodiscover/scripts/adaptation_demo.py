"""Discover, review and promote a held-out class, then score untouched events."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from scripts.holdout_experiment import draw_pairs, fit_draw_model, hidden_event_labels
from src.adapt import promote_cluster
from src.classify import MODALITIES, load_embeddings, load_head, predict_events, save_head
from src.cluster import discover, save_coordinates
from src.config import ProjectConfig, get_config
from src.novelty import load_gate, save_gate
from src.schema import State, atomic_write, save_json, save_predictions


def _cohort(manifest: pd.DataFrame, pair: tuple[str, str], config: ProjectConfig) -> tuple[set[str], dict[str, str]]:
    all_hidden = hidden_event_labels(manifest, pair)
    test = set(manifest.loc[manifest["split"].eq("test"), "event_id"])
    rng = Random(config.seed)
    for name in pair:
        available = sorted(event for event, label in all_hidden.items() if label == name)
        held_test = sorted(test.intersection(available))
        # Ingestion can put all recordings of a held-out species in test. Reserve a disjoint subset first.
        if len(set(available) - test) < 4 and len(held_test) >= 5:
            rng.shuffle(held_test)
            test.difference_update(held_test[:min(len(held_test) - 1, max(4, len(held_test) // 2))])
    return test, all_hidden


def _plot(table: pd.DataFrame, path: Path, fixture: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    for idx, phase in enumerate(("before", "after")):
        values = [100 * value if pd.notna(value) else 0 for value in table[phase]]
        bars = axis.bar([x + idx * 0.32 for x in range(len(table))], values, width=0.32, label=phase.capitalize(),
                        color=("#507d98", "#3d8667")[idx])
        axis.bar_label(bars, labels=[f"{value:.0f}%" if pd.notna(raw) else "n/a"
                                    for value, raw in zip(values, table[phase])], padding=3)
    axis.set_xticks([0.16, 1.16], ["Old-class top-1", "New class accepted as known"])
    axis.set(ylim=(0, 112), ylabel="Percent of reserved test events",
             title="Class growth after cluster review" + (" (synthetic fixture)" if fixture else ""))
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="upper center", ncols=2)
    try:
        atomic_write(path, lambda temporary: figure.savefig(temporary, dpi=160))
    finally:
        plt.close(figure)


def run_demo(config: ProjectConfig) -> dict:
    """Exercise promotion in an isolated model directory and publish its measured outcomes."""
    if not config.paths.manifest.is_file():
        raise FileNotFoundError("Build the demo manifest and pretrained embedding caches before running adaptation")
    manifest = pd.read_parquet(config.paths.manifest)
    pair = draw_pairs(manifest, config)[0]
    reserved, truth = _cohort(manifest, pair, config)
    fixture = bool(manifest["source_dataset"].str.startswith(("fixture:", "stub_")).any())
    config.paths.outputs.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="promotion-", dir=config.paths.outputs) as temporary:
        root = Path(temporary)
        paths = config.paths.model_copy(update={"outputs": root, "model_directory": root / "models"})
        scenario = config.model_copy(update={"paths": paths, "holdout_species": list(pair)})
        fitted = {}
        for modality in MODALITIES:
            if not manifest["modality"].eq(modality).any():
                continue
            embeddings = load_embeddings(modality, manifest, scenario, refit_noise=True)
            model = fit_draw_model(modality, manifest, scenario, embeddings)
            if model is None:
                continue
            head, gate, _, _ = model
            save_head(head, scenario)
            save_gate(gate, scenario)
            fitted[modality] = (head, gate, embeddings)
        if not fitted:
            raise ValueError("Adaptation needs fitted pre-promotion heads with cached train and validation media")
        baseline = {row.event_id: row for row in predict_events(manifest, scenario, fitted=fitted)}
        discovery = manifest.loc[~manifest["event_id"].isin(reserved)]
        pool = [row for event, row in baseline.items() if event not in reserved]
        grouped = discover(pool, discovery, scenario, embeddings={key: val[2] for key, val in fitted.items()})
        options = []
        for cluster in grouped.clusters:
            labels = {truth.get(event) for event in cluster.member_event_ids}
            novel = sum(baseline[event].state == State.NOVEL for event in cluster.member_event_ids)
            if not cluster.environmental_artifact and len(labels) == 1 and None not in labels and novel and cluster.size >= 4:
                name = next(iter(labels))
                if any(truth.get(event) == name for event in reserved):
                    options.append((novel, cluster.size, name, cluster))
        if not options:
            raise ValueError("No pure held-out cluster with novel members and four reviewable events was discovered")
        novel, _, name, candidate = max(options, key=lambda item: item[:3])
        print(f"Novel cluster {candidate.cluster_id} has {novel} novel events for {name}")
        save_json(root / "clusters.json", {"stub": False, "clusters": [
            item.model_dump(mode="json") for item in grouped.clusters]})
        save_coordinates(grouped.coordinates, root / "embedding_2d.parquet")
        save_predictions(grouped.predictions, root)
        promotion = promote_cluster(candidate.cluster_id, name, "simulated holdout reviewer", scenario)
        print(f"Promoted cluster {candidate.cluster_id} as {name}")

        updated = {modality: (load_head(modality, scenario), load_gate(modality, scenario), cache)
                   for modality, (_, _, cache) in fitted.items()}
        scored = {row.event_id: row for row in predict_events(manifest, scenario, fitted=updated) if row.event_id in reserved}
        old_classes = {label for head, _, _ in fitted.values() for label in head.classes}
        old_truth = hidden_event_labels(manifest.loc[manifest["event_id"].isin(reserved)], sorted(old_classes))
        new_test = sorted(event for event in reserved if truth.get(event) == name)

        def top1(predictions) -> float | None:
            if not old_truth:
                return None
            return sum(bool(predictions[event].top_k and predictions[event].top_k[0].species == label)
                       for event, label in old_truth.items()) / len(old_truth)

        def accepted(predictions) -> int:
            return sum(predictions[event].state == State.KNOWN and predictions[event].species == name for event in new_test)

        old_before, old_after = top1(baseline), top1(scored)
        new_before, new_after = accepted(baseline), accepted(scored)
        delta = None if old_before is None else 100 * (old_after - old_before)
        table = pd.DataFrame([
            {"metric": "old_class_top1", "before": old_before, "after": old_after, "samples": len(old_truth)},
            {"metric": "new_class_known", "before": new_before / len(new_test), "after": new_after / len(new_test),
             "samples": len(new_test)},
        ])
        print(f"Known decisions on reserved {name} samples increased from {new_before} to {new_after} of {len(new_test)}")
        print("Old-class top-1 change " + ("unmeasured" if delta is None else f"{delta:+.2f} percentage points"))
        print(table.to_string(index=False))
        report = {"fixture": fixture, "heldout_species": list(pair), "promoted_species": name,
                  "manifest_sha256": hashlib.sha256(config.paths.manifest.read_bytes()).hexdigest(),
                  "cluster_id": candidate.cluster_id, "novel_before_promotion": novel, "cluster_status": "promoted",
                  "known_after_promotion": new_after, "forgetting_delta_points": delta,
                  "meets_acceptance": new_after > new_before and delta is not None and abs(delta) < 2,
                  "reserved_test_event_ids": sorted(reserved), "measurements": table.to_dict(orient="records"),
                  "promotion": promotion}
        for row in report["measurements"]:
            for key in ("before", "after"):
                if pd.isna(row[key]):
                    row[key] = None
        output = config.paths.outputs / "adaptation_demo"
        for item in ("clusters.json", "embedding_2d.parquet", "adaptation_log.json", "predictions.json", "predictions.csv"):
            atomic_write(output / item, lambda path: path.write_bytes((root / item).read_bytes()))
        atomic_write(config.paths.outputs / "adaptation_before_after.csv", lambda path: table.to_csv(path, index=False))
        save_json(config.paths.outputs / "adaptation_before_after.json", report)
        _plot(table, config.paths.figures / "adaptation_before_after.png", fixture)
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        run_demo(get_config())
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
