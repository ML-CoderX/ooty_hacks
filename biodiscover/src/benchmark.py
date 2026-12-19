"""Build split-safe, frozen observations and score the grading criteria."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
from threadpoolctl import threadpool_limits

from .classify import MODALITIES, MediaEmbeddings, load_embeddings
from .config import ProjectConfig
from .ecology import EcologyPrior, event_context
from .evaluation_metrics import (ARMS, DROPOUT_PERCENTAGES, LEVELS, NOVELTY_FPR, SECTIONS, STATES, Sample, aggregate, calibration, rank_novelty,
                                 rate, sample, score_classes, score_noise, score_truth, selective)
from .explain import explain_all
from .explain_text import render_explanation
from .fusion import Reliability, combine_modalities, fit_reliability
from .fusion_events import event_prediction, group_events
from .fusion_inputs import collect_observations, validation_examples
from .logging_utils import get_logger
from .readme_evidence import collect_readme_evidence
from .schema import Prediction, State, validate_manifest
from .vision import image_truth

LOG = get_logger(__name__)
STAGES = ("ingest", "adaption", "embed", "train", "predict", "cluster", "explain", "evaluate")
UNKNOWN_ARTIFACT_REASON = "No matching adaptation demo artifact was available. Run scripts/adaptation_demo.py."


@dataclass
class Fold:
    """Frozen outputs of one holdout experiment, before metric reduction."""

    config: ProjectConfig
    truth: dict[str, tuple[str, str | None]] = field(default_factory=dict)
    validation_known: list[float] = field(default_factory=list)
    events: dict = field(default_factory=dict)
    predictions: dict[str, Prediction] = field(default_factory=dict)
    explained: list[Prediction] = field(default_factory=list)
    global_predictions: dict[str, Prediction] = field(default_factory=dict)
    reliability: Reliability = field(default_factory=lambda: Reliability({}))
    prior: EcologyPrior | None = None
    modalities: tuple[str, ...] = ()
    discovery: object | None = None
    degradations: dict = field(default_factory=dict)
    failures: Counter = field(default_factory=Counter)
    reason: str | None = None


def assert_disjoint(manifest: pd.DataFrame) -> None:
    """Reject overlaps in record IDs or event IDs before fitting or scoring."""
    reference = manifest.loc[manifest["split"].isin(["train", "val"])]
    held = manifest.loc[manifest["split"].eq("test")]
    for key in ("id", "event_id"):
        overlap = set(reference[key]) & set(held[key])
        if overlap:
            raise ValueError(f"Test {key} overlaps train/validation: {sorted(overlap)[:5]}")


def _truth(manifest: pd.DataFrame, known: set[str], hidden: set[str], split: str) -> dict:
    result = {}
    for event, group in manifest.loc[manifest["split"].eq(split)].groupby("event_id"):
        if group["label"].isna().any():
            continue
        animals = {label for label in group["label"] if image_truth(label) == 1}
        if not animals:
            result[event] = ("noise", None)
        elif animals - (known | hidden):
            continue
        elif len(animals) > 1:
            result[event] = ("ambiguous", None)
        else:
            label = next(iter(animals))
            result[event] = ("novel" if label in hidden else "known", label)
    return result


def _degrade(fold: Fold, manifest: pd.DataFrame, observations, fitted, fast: bool, encoders: dict) -> dict:
    """Perturb raw media, keeping the cohort fixed across each severity series."""
    from .audio_model import load_encoder
    from .fusion_inputs import _augment_audio, _augment_image, _blur_reference, _valid_image_quality

    result = {kind: {level: [] for level in levels} for kind, levels in LEVELS.items()}
    # Deduplicate the media used for degradation while preserving real support.
    usable = [item for item in observations if item.row.split == "test" and fold.truth.get(item.row.event_id, (None,))[0] == "known"
              and item.signal.probabilities and not item.row.source_dataset.startswith(("fixture:", "stub_"))]
    if not usable:
        return result
    types = {"audio_snr": ("audio", 0), "image_blur": ("image", 0), "image_occlusion": ("image", 1)}
    reference_rows = validate_manifest(manifest)
    reference = _blur_reference(reference_rows, _valid_image_quality(reference_rows, fold.config))
    for kind, (modality, offset) in types.items():
        if modality not in fitted:
            continue
        head, _, _ = fitted[modality]
        rows = sorted((item for item in usable if item.row.modality == modality and item.row.label in head.classes),
                      key=lambda item: item.row.id)
        if fast and len(rows) > 6:
            indices = np.random.default_rng(fold.config.seed).choice(len(rows), 6, replace=False)
            rows = [rows[i] for i in sorted(indices)]

        def audio_encoder():
            key = head.encoder, repr(fold.config.audio)
            if key not in encoders:
                encoders[key] = load_encoder(fold.config, head.encoder)
            return encoders[key]

        for number, item in enumerate(rows):
            row = item.row
            predictions = {"clean": item.signal.probabilities}
            for i, level in enumerate(LEVELS[kind][1:]):
                try:
                    if modality == "audio":
                        _, vectors = _augment_audio(row, head, i + 3 * number, fold.config, encoder_loader=audio_encoder)
                    else:
                        _, vectors = _augment_image(row, head, offset + 3 * i, reference, fold.config)
                    cache = MediaEmbeddings({row.id: vectors} if len(vectors) else {}, set(), head.encoder, "degraded")
                    predictions[level] = head.probabilities(cache, [row.id]).iloc[0].dropna().to_dict()
                except (ImportError, RuntimeError) as error:
                    LOG.warning("%s degradation unavailable (%s)", kind, type(error).__name__)
                    fold.failures[f"{kind}_encoder_unavailable"] += 1
                    break
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    fold.failures[f"{kind}_{type(error).__name__}"] += 1
                    break
            if len(predictions) == len(LEVELS[kind]):
                for level, scores in predictions.items():
                    result[kind][level].append((row.label, scores))
            elif fold.failures[f"{kind}_encoder_unavailable"]:
                break
    return result


def _build_fold(manifest: pd.DataFrame, config: ProjectConfig, pair: tuple[str, ...], fast: bool, encoders: dict) -> Fold:
    from scripts.holdout_experiment import fit_draw_model

    scoped = config.model_copy(update={"holdout_species": list(pair)})
    fold = Fold(scoped)
    fitted = {}
    for modality in MODALITIES:
        if not manifest["modality"].eq(modality).any():
            continue
        cache = load_embeddings(modality, manifest, scoped, refit_noise=bool(pair))
        model = fit_draw_model(modality, manifest, scoped, cache, fast=fast)
        if model is not None:
            head, gate, _, _ = model
            fitted[modality] = (head, gate, cache)
    fold.modalities = tuple(fitted)
    if not fitted:
        fold.reason = "insufficient cached train or validation embeddings"
        return fold
    observations, heads = collect_observations(manifest, scoped, fitted=fitted)
    baseline, _ = collect_observations(manifest, scoped, fitted=fitted, adaptive=False)
    fold.reliability = fit_reliability(validation_examples(observations, heads, manifest, scoped, augment=not fast), scoped)
    fold.prior = EcologyPrior.load(scoped)
    events = group_events(manifest, observations)
    total = [event_prediction(event, item, fold.reliability, fold.prior, scoped) for event, item in events.items()]
    known = {label for head in heads.values() for label in head.classes}
    fold.truth = _truth(manifest, known, set(pair), "test")
    fold.events = {event: item for event, item in events.items() if event in fold.truth}
    fold.global_predictions = {
        event: event_prediction(event, item, fold.reliability, fold.prior, scoped)
        for event, item in group_events(manifest, baseline).items() if event in fold.truth
    }
    hidden = {event: label for event, (state, label) in fold.truth.items() if state == "novel"}
    if pair:
        from .cluster import discover

        clustering = scoped.clustering.model_copy(update={"ssl_epochs": min(2, scoped.clustering.ssl_epochs)}) if fast else scoped.clustering
        discovery_config = scoped.model_copy(update={"clustering": clustering})
        fold.discovery = discover(total, manifest, discovery_config,
                                  embeddings={name: values[2] for name, values in fitted.items()},
                                  hidden_labels=hidden, compare_ssl=True, augment_media=not fast)
    fold.explained = explain_all(fold.discovery.predictions if fold.discovery else total, manifest,
                                 clusters=fold.discovery.clusters if fold.discovery else (), config=scoped)
    fold.predictions = {item.event_id: item for item in fold.explained if item.event_id in fold.truth}
    for event, (state, _) in _truth(manifest, known, set(pair), "val").items():
        if state == "known" and any(signal.probabilities for signal in events[event].signals.values()):
            fused = combine_modalities(events[event].signals, events[event].quality, scoped, fold.reliability)
            fold.validation_known.append(fused.novelty)
    fold.degradations = _degrade(fold, manifest, observations, fitted, fast, encoders)
    return fold


def _explanation_matches(item: Prediction) -> bool:
    evidence = item.evidence_breakdown
    try:
        output = evidence["outcome"]
        text, tokens = render_explanation(evidence)
        return (output["state"] == item.state.value and output["species"] == item.species
                and output["confidence"] == item.confidence and tokens == evidence["numeric_mentions"]
                and evidence["novelty"]["score"] == item.novelty_score
                and evidence["priority"]["value"] == item.investigation_priority
                and {name: values["weight"] for name, values in evidence["modalities"].items()}
                == {name: getattr(item.modality_weights, name) for name in item.modalities_used}
                and text == item.explanation)
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def _ablation_scores(samples) -> dict:
    scores = score_classes(samples)
    return {key: scores[key] for key in ("top_1", "macro_f1", "balanced_accuracy", "probability_coverage")}


def _score_fold(fold: Fold) -> tuple[dict, dict]:
    """Score one frozen fold. Evaluation replays this reducer without changing its input."""
    config, records, truth = fold.config, fold.predictions, fold.truth
    known = {event: value for event, (state, value) in truth.items() if state == "known"}
    reference = {event: state == "novel" for event, (state, _) in truth.items() if state in ("known", "novel")}
    ranked_cases = [(hidden, records[event].novelty_score) for event, hidden in reference.items()
                    if event in records and records[event].top_k]
    rank, roc = rank_novelty([label for label, _ in ranked_cases], [value for _, value in ranked_cases])
    policies = {}
    for name, predictions in (("adaptive_per_class", records), ("global_threshold", fold.global_predictions)):
        known_false = [predictions[event].state == State.NOVEL for event in known if event in predictions]
        hidden_detected = [predictions[event].state == State.NOVEL for event, is_hidden in reference.items()
                           if is_hidden and event in predictions]
        novel_calls = [reference[event] for event, prediction in predictions.items()
                       if event in reference and prediction.state == State.NOVEL]
        policy_states = {event: item.state.value for event, item in predictions.items()}
        policies[name] = {"known_wrongly_novel_rate": rate(known_false), "hidden_novel_recall": rate(hidden_detected),
                          "novel_precision": rate(novel_calls),
                          "four_state_confusion_matrix": sample(score_truth(truth, policy_states), len(policy_states))}
    states = {event: item.state.value for event, item in records.items()}
    validation = sorted(fold.validation_known)
    cut = validation[int(np.ceil((1 - NOVELTY_FPR) * len(validation))) - 1] if validation else None
    point = {"validation_cutoff": sample(cut, len(validation), "val")}
    called = {event for event in reference if cut is not None and event in records and records[event].top_k
              and records[event].novelty_score > cut}
    for label, group in (("known_fpr", False), ("hidden_recall", True)):
        point[label] = rate([event in called for event, hidden in reference.items() if hidden == group]
                            if cut is not None else [])
    point["precision"] = rate([hidden for event, hidden in reference.items() if event in called])
    unknown = {**rank, "gate_comparison": policies, "validation_fixed_5pct": point,
               "four_state_confusion_matrix": sample(score_truth(truth, states), len(states))}
    recognition = {mode: [] for mode in ("audio_only", "image_only", "fused")}
    ablations = {mode: [] for mode in ARMS}
    paired = []
    for event_id, label in known.items():
        event = fold.events[event_id]
        signals = event.signals
        audio, image = [combine_modalities({name: signals[name]} if name in signals else {}, event.quality, config,
                                          fold.reliability).probabilities for name in MODALITIES]
        post = {item.species: item.prob for item in records[event_id].top_k_final}
        for name, scores in zip(MODALITIES, (audio, image)):
            if name in fold.modalities and any(row.modality == name for row in event.rows):
                recognition[f"{name}_only"].append((label, scores))
        recognition["fused"].append((label, post))
        if not audio or not image:
            continue
        equal = combine_modalities(signals, event.quality, config, equal=True).probabilities
        adaptive = combine_modalities(signals, event.quality, config, fold.reliability).probabilities
        for arm, scores in zip(ARMS, (audio, image, equal, adaptive, post)):
            ablations[arm].append((label, scores))
        paired.append((event_id, event, label))
    recognition_result = {key: score_classes(items) for key, items in recognition.items()}
    ablation = {key: _ablation_scores(items) for key, items in ablations.items()}
    fused_top = ablation["fused_ecological_prior"]["top_1"].value
    single = ablation["audio_only"]["top_1"].value, ablation["image_only"]["top_1"].value
    gain = fused_top - max(single) if fused_top is not None else None
    ordered = np.random.default_rng(config.seed).permutation(len(paired)).tolist()
    dropout = {}
    for modality in MODALITIES:
        for percent in DROPOUT_PERCENTAGES:
            dropped = set(ordered[:round(percent * len(paired) / 100)])
            rerun = []
            for index, (_, event, label) in enumerate(paired):
                signals = {name: signal for name, signal in event.signals.items() if index not in dropped or name != modality}
                fused = combine_modalities(signals, event.quality, config, fold.reliability).probabilities
                final, _ = fold.prior.posterior(fused, event_context(event.rows))
                rerun.append((label, final))
            dropout[f"drop_{modality}_{percent}"] = {**_ablation_scores(rerun), "events_dropped": sample(len(dropped), len(paired))}
    conflicts = [item for item in records.values() if item.conflict]
    verifiable = [item for item in conflicts if item.event_id in known]
    resolved = [item for item in verifiable if item.state == State.KNOWN]
    integration = {"ablations": ablation, "dropout": dropout,
                   "fused_gain_over_best_single": sample(gain, len(paired)),
                   "conflicts": {"count": sample(len(conflicts), len(records)),
                                 "resolved_known": sample(len(resolved), len(verifiable)),
                                 "resolved_correctly": sample(sum(item.species == known[item.event_id] for item in resolved),
                                                              len(verifiable)),
                                 "resolved_accuracy": rate([item.species == known[item.event_id] for item in resolved])}}
    cases = [(max(scores.values()), max(sorted(scores), key=scores.get) == label)
             for label, scores in recognition["fused"] if scores]
    calibration_metrics, reliability = calibration(cases, config.classification.ece_bins)
    accepted = [(records[event].confidence, records[event].species == label) for event, label in known.items()
                if event in records and records[event].state == State.KNOWN]
    curve = selective(accepted, len(known))
    accepted_metrics, _ = calibration(accepted, config.classification.ece_bins)
    calibration_metrics["confidence_error_auroc"] = accepted_metrics["confidence_error_auroc"]
    calibration_metrics["selective_prediction"] = sample(curve, len(known))
    if curve is not None:
        reliability["curve"] = curve
    elif reliability:
        reliability.pop("curve", None)
    noise = [(truth[event][0] != "noise", item.state != State.NOISE) for event, item in records.items()
             if fold.events[event].signals]
    degradation = {kind: {level: _ablation_scores(fold.degradations.get(kind, {}).get(level, [])) for level in levels}
                   for kind, levels in LEVELS.items()}
    uncertainty = {"biological_vs_noise": score_noise(noise), **calibration_metrics,
                   "calibration_by_modality": {
                       mode: calibration([(max(scores.values()), max(sorted(scores), key=scores.get) == label)
                                          for label, scores in recognition[mode] if scores],
                                         config.classification.ece_bins)[0]["ece"] for mode in recognition},
                   "degradation": degradation,
                   "missing_calibrated_predictions": sample(len(known) - len(cases), len(known))}
    clustering = {}
    for name in ("without_ssl", "with_ssl"):
        run = fold.discovery.metrics.get(name, {}) if fold.discovery else {}
        clustering[name] = {key: sample(run.get(key), run.get("pool_events" if key in ("silhouette", "cluster_count")
                                                            else "heldout_events", 0), "discovery")
                            for key in ("silhouette", "ari", "nmi", "purity", "cluster_count",
                                        "heldout_cluster_count", "heldout_species_count")}
        clustering[name]["environmental_artifact_fraction"] = sample(
            run.get("environmental_artifact_fraction"), run.get("cluster_count", 0), "discovery")
    explained = [item for item in fold.explained if item.evidence_breakdown]
    queue = sorted((item for item in explained if item.state != State.NOISE
                    and not item.evidence_breakdown["priority"].get("excluded_reason")
                    and not (item.evidence_breakdown.get("cluster") or {}).get("environmental_artifact")),
                   key=lambda item: (-item.investigation_priority, item.event_id))
    explainability = {"explanation_coverage": rate([bool(item.explanation.strip()) for item in fold.explained], "manifest"),
                      "evidence_breakdown_coverage": rate([bool(item.evidence_breakdown) for item in fold.explained], "manifest"),
                      "consistency_pass_rate": rate([_explanation_matches(item) for item in explained], "manifest"),
                      "investigation_queue": {f"hidden_share_top_{limit}": rate(
                          [truth.get(item.event_id, (None,))[0] == "novel" for item in queue[:limit]], "review_queue")
                          for limit in (20, 50)}}
    plots = {"classification": recognition, "roc": roc, "novelty": ranked_cases,
             "reliability": reliability, "coordinates": fold.discovery.coordinates if fold.discovery else None}
    report = dict(zip(SECTIONS[:6], (recognition_result, unknown, integration, uncertainty, clustering, explainability)))
    return report, plots


def _artifact_control(config: ProjectConfig) -> Sample:
    from .cluster import _assign, build_cluster

    size = max(5, config.thresholds.cluster_min_size)
    points = np.random.default_rng(config.seed).normal(0, 0.025, size=(2 * size, 2))
    points[size:] += 8
    ids = [f"control-{i}" for i in range(2 * size)]
    injected = set(ids[:size])
    rows = pd.DataFrame([
        {"id": key, "event_id": key, "path": f"{key}.wav", "site_id": "injected" if key in injected else key,
         "habitat": None, "modality": "audio", "quality_flags": []} for key in ids
    ])
    predictions = {key: Prediction(
        event_id=key, state=State.NOVEL, species=None, confidence=0.5, top_k=[], novelty_score=0.8, cluster_id=-1,
        modalities_used=["audio"], modality_weights={"audio": 1, "image": 0},
        quality={"audio_snr_db": None, "image_blur": None, "image_occlusion": None},
        eco_plausibility=0.5, conflict=False, explanation="Synthetic clustering control.",
        investigation_priority=0, evidence={"audio_segments": [], "image_boxes": []},
    ) for key in ids}
    labels, _ = _assign(points, size)
    coordinates = pd.DataFrame({"event_id": ids, "x": points[:, 0], "y": points[:, 1], "cluster": labels})
    groups = [build_cluster(int(key), members, rows, predictions, config,
                            dict.fromkeys(injected, config.audio.snr_floor_db - 10), {})
              for key, members in coordinates.loc[coordinates["cluster"] >= 0].groupby("cluster")]
    caught = any(injected <= set(group.member_event_ids) and group.environmental_artifact for group in groups)
    return sample(caught, size, "synthetic_control")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _adaptation(inputs: Path, manifest: pd.DataFrame, fixture: bool) -> dict:
    path = inputs / "adaptation_before_after.json"
    report = _read(path) if not manifest.empty else {}
    usable = (bool(report) and not manifest.empty and bool(report.get("fixture")) == fixture
              and bool(report.get("reserved_test_event_ids"))
              and set(report["reserved_test_event_ids"]) <= set(manifest.loc[manifest["split"].eq("test"), "event_id"]))
    if usable and report.get("manifest_sha256"):
        usable = report["manifest_sha256"] == manifest.attrs.get("sha256")
    by_name = {item["metric"]: item for item in report.get("measurements", [])} if usable else {}
    old, new = by_name.get("old_class_top1", {}), by_name.get("new_class_known", {})
    return {
        "forgetting_delta_points": sample(report.get("forgetting_delta_points") if usable else None,
                                         old.get("samples", 0), reason=None if usable else UNKNOWN_ARTIFACT_REASON),
        "old_class_accuracy_before": sample(old.get("before"), old.get("samples", 0)),
        "old_class_accuracy_after": sample(old.get("after"), old.get("samples", 0)),
        "new_class_accuracy_before": sample(new.get("before"), new.get("samples", 0)),
        "new_class_accuracy_after": sample(new.get("after"), new.get("samples", 0)),
        "source": str(path) if usable else None,
    }


def _failures(inputs: Path, config: ProjectConfig, folds: list[Fold], manifest: pd.DataFrame) -> dict:
    audit = _read(inputs / "data_audit.json")
    if audit.get("manifest_sha256") != manifest.attrs.get("sha256"):
        audit = {}
    result = {name: sample(audit.get(name), len(manifest) if audit else 0, "ingest")
              for name in ("corrupt_files", "duplicates_removed", "missing_values_total", "missing_files")}
    for flag in ("corrupt_media", "missing_file", "zero_length"):
        result[f"manifest_{flag}"] = sample(
            int(sum(flag in flags for flags in manifest["quality_flags"])) if not manifest.empty else None,
            len(manifest), "manifest",
        )
    for modality in MODALITIES:
        path = config.paths.cache / "quality" / f"{modality}.parquet"
        counts, n = Counter(), 0
        if path.is_file():
            frame = pd.read_parquet(path)
            if "scope" in frame:
                frame = frame.loc[frame["scope"].eq("recording")]
            if "id" in frame and not manifest.empty:
                frame = frame.loc[frame["id"].isin(manifest["id"])]
            n = len(frame)
            for flags in frame.get("quality_flags", []):
                counts.update(set(flags) if flags is not None else ())
        result[modality] = {key: sample(counts[key] if n else None, n, "embed")
                            for key in ("corrupt_media", "missing_file", "zero_length")}
    result["degradation"] = sample(dict(sum((fold.failures for fold in folds), Counter())), len(manifest))
    return result


def _adaption_diagnostic(inputs: Path, manifest: pd.DataFrame, fixture: bool) -> dict:
    """Use only the provider ablation produced for the report's manifest."""
    diagnostic = _read(inputs / "diagnostics.json")
    same_manifest = bool(manifest.attrs.get("sha256")) and (
        diagnostic.get("adaption_effect_manifest_sha256") == manifest.attrs.get("sha256"))
    effect = diagnostic.get("adaption_effect", {}) if same_manifest and not fixture else {}
    support = effect.get("support", {})
    return {
        "status": effect.get("status", "unmeasured"),
        "reason": effect.get("reason") or (None if effect else "synthetic_manifest" if fixture else "no_matching_ablation"),
        **{arm: {
            "few_shot_accuracy": sample(effect.get(arm, {}).get("few_shot_accuracy"), support.get("few_shot_test_events", 0)),
            "heldout_novelty_auroc": sample(effect.get(arm, {}).get("heldout_novelty_auroc"),
                                           support.get("known_test_events", 0) + support.get("heldout_test_events", 0)),
        } for arm in ("without_adaption", "with_adaption")},
    }


def collect_report(
    config: ProjectConfig, inputs: Path, *, fast: bool, stub: bool,
) -> tuple[dict, list[dict], float]:
    """Run held-out experiments from immutable manifests and emit a deterministic report payload."""
    start = perf_counter()
    manifest = pd.DataFrame()
    fixture = False
    folds = []
    pairs: list[tuple[str, ...]] = []
    status = "stub" if stub else "missing_manifest"
    if not stub and config.paths.manifest.is_file():
        from scripts.holdout_experiment import draw_pairs

        manifest = pd.read_parquet(config.paths.manifest)
        assert_disjoint(manifest)
        validate_manifest(manifest)
        manifest.attrs["sha256"] = hashlib.sha256(config.paths.manifest.read_bytes()).hexdigest()
        fixture = bool(manifest["source_dataset"].str.startswith(("fixture:", "stub_")).any())
        try:
            pairs = draw_pairs(manifest, config)
        except ValueError:
            if config.holdout_species:
                raise
            LOG.warning("Three paired holdouts are unavailable. Scoring known species on the original test split.")
            pairs = [()]
        encoders: dict = {}
        with threadpool_limits(limits=2):
            for pair in pairs:
                folds.append(_build_fold(manifest, config, pair, fast, encoders))
        if any(fold.predictions for fold in folds):
            status = "fixture" if fixture else "measured"
        else:
            status = "missing_labeled_test_events" if any(fold.modalities for fold in folds) else "missing_embeddings"
    if not folds:
        folds = [Fold(config, reason=status)]

    scores, plots = zip(*[_score_fold(fold) for fold in folds])
    scored_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    metrics = aggregate(list(scores), config.seed, scored_at)
    reproducible = None
    if status in ("measured", "fixture"):
        with threadpool_limits(limits=2):
            repeated = [_score_fold(_build_fold(manifest, config, pair, fast, encoders))[0] for pair in pairs]
        reproducible = aggregate(repeated, config.seed, scored_at) == metrics
    metrics["clustering_quality"].update(aggregate([{"injected_artifact_caught": _artifact_control(config)
                                                     if not stub else sample(None, 0, "synthetic_control")}],
                                                  config.seed, scored_at))
    metrics["unknown_detection"]["holdout_draws"] = [
        {"species": list(pair), "scores": aggregate([record["unknown_detection"]], config.seed, scored_at)}
        for pair, record in zip(pairs, scores) if pair
    ]
    metrics["unknown_detection"]["state_labels"] = STATES
    metrics["clustering_quality"]["holdout_draws"] = [
        {"species": list(pair), "scores": aggregate([record["clustering_quality"]], config.seed, scored_at)}
        for pair, record in zip(pairs, scores) if pair
    ]
    metrics["adaptation"] = _adaptation(inputs, manifest, fixture)
    adaptation_note = metrics["adaptation"].pop("source")
    metrics["adaptation"] = aggregate([metrics["adaptation"]], config.seed, scored_at)
    metrics["adaptation"]["source"] = adaptation_note
    adaption = _adaption_diagnostic(inputs, manifest, fixture or stub)
    status_info = {name: adaption.pop(name) for name in ("status", "reason")}
    metrics["adaptation"]["adaption_effect"] = {**status_info, **aggregate([adaption], config.seed, scored_at)}
    runtime = _read(inputs / "stage_runtime.json") if not stub else {}
    if runtime.get("manifest_sha256") != manifest.attrs.get("sha256"):
        runtime = {}
    basis = {"manifest": manifest.attrs.get("sha256"), "seed": config.seed, "fast": fast,
             "metrics": aggregate(list(scores), config.seed, "")}
    fingerprint = hashlib.sha256(json.dumps(basis, sort_keys=True, allow_nan=False).encode()).hexdigest()
    metrics["system"] = {
        "status": status, "fixture": fixture, "fast": fast, "seed": config.seed, "timestamp": scored_at,
        "failures_by_draw": [fold.reason for fold in folds if fold.reason],
        "score_fingerprint": fingerprint,
        **aggregate([{
            "events_processed": sample(sum(len(fold.explained) for fold in folds),
                                       sum(len(fold.explained) for fold in folds), "manifest"),
            "test_events_scored": sample(sum(len(fold.predictions) for fold in folds),
                                         sum(len(fold.truth) for fold in folds)),
            "draws_requested": sample(3, len(pairs)),
            "draws_scored": sample(sum(bool(fold.predictions) for fold in folds), len(pairs)),
            "synthetically_paired_events": sample(
                manifest.loc[manifest["synthetic_pairing"], "event_id"].nunique() if not manifest.empty else None,
                manifest["event_id"].nunique() if not manifest.empty else 0, "manifest"),
            "wall_clock_seconds_per_stage": {stage: sample(runtime.get(stage), 1 if stage in runtime else 0, "pipeline")
                                             for stage in STAGES},
            "failures": _failures(inputs, config, folds, manifest) if not stub else {},
            "pipeline_failures": sample(runtime.get("failures"), len(runtime.get("failures", {})), "pipeline"),
            "reproducibility_check": sample(reproducible,
                                            sum(len(fold.predictions) for fold in folds), "test"),
        }], config.seed, scored_at),
        "reproducibility_scope": "Independent same-seed holdout refits and scoring on the same manifest and frozen encoder caches",
        "readme_evidence": collect_readme_evidence(inputs, config.paths.manifest),
    }
    return {key: metrics[key] for key in SECTIONS}, list(plots), perf_counter() - start
