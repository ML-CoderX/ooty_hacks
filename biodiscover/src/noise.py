"""Separate environmental background from biological audio with a frozen-feature head."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .audio import cached_windows, encode_windows, manifest_audio
from .audio_model import load_encoder
from .audio_signal import audio_quality, iter_windows, load_audio
from .config import ROOT, ProjectConfig, get_config
from .evaluate import binary_noise_metrics, save_audio_evaluation
from .ingest.esc50 import NOISE_CLASSES
from .logging_utils import configure_logging, get_logger
from .schema import AudioSegment, ManifestRow, atomic_write, is_noise_label, save_json

LOG = get_logger(__name__)
SPECIES_SCORES = Mapping[tuple[str, int], Mapping[str, float]]


@dataclass(frozen=True)
class NoiseHead:
    """Portable parameters for a logistic model on standardized embeddings."""

    encoder: str
    center: np.ndarray
    scale: np.ndarray
    coefficient: np.ndarray
    intercept: float

    def predict(self, vectors: np.ndarray) -> np.ndarray:
        """Return calibrated-by-training logistic probabilities for biological activity."""
        if vectors.ndim != 2 or vectors.shape[1] != len(self.center):
            raise ValueError("Audio features do not match the noise head dimension")
        return expit((vectors - self.center) / self.scale @ self.coefficient + self.intercept)

    def save(self, path: Path) -> None:
        """Save the head without serializing executable objects."""
        save_json(path, {"encoder": self.encoder, "center": self.center.tolist(), "scale": self.scale.tolist(),
                         "coefficient": self.coefficient.tolist(), "intercept": self.intercept})

    @classmethod
    def load(cls, path: Path) -> NoiseHead:
        """Load previously calibrated parameters for the same embedding encoder."""
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["encoder"], np.asarray(data["center"]), np.asarray(data["scale"]),
                   np.asarray(data["coefficient"]), float(data["intercept"]))


def _target(row: ManifestRow) -> int | None:
    source = row.source_dataset.casefold()
    if source == "esc50" and row.label in {f"noise:{label}" for label in NOISE_CLASSES}:
        return 0
    if source in {"birdclef-2024", "birdclef-local", "wikimedia-commons"} and row.label and not is_noise_label(row.label):
        return 1
    return None


def _source_group(row: ManifestRow) -> str:
    clip = next((flag for flag in row.quality_flags if flag.startswith("esc50_source_clip:")), None)
    return clip or str((ROOT / row.path).resolve())


def _vectors(windows: pd.DataFrame) -> np.ndarray:
    return np.stack([np.load(path, allow_pickle=False) for path in windows["embedding_path"]])


def fit_noise_classifier(
    windows: pd.DataFrame, rows: Sequence[ManifestRow], config: ProjectConfig,
    *, evaluate: bool = True,
) -> tuple[NoiseHead | None, dict[str, Any]]:
    """Fit on train source groups while protecting the manifest's held-out source groups."""
    labels = {row.id: _target(row) for row in rows}
    groups = {row.id: _source_group(row) for row in rows}
    splits = {row.id: row.split for row in rows}
    labeled = windows[windows["id"].map(labels).notna()].copy()
    if labeled.empty:
        return None, {"status": "unmeasured", "reason": "missing_labeled_bird_or_esc50_training_windows"}
    labeled["target"] = labeled["id"].map(labels).astype(int)
    labeled["group"] = labeled["id"].map(groups)
    labeled["split"] = labeled["id"].map(splits)
    test = labeled[labeled["split"] == "test"]
    protected = set(labeled.loc[labeled["split"].isin(["val", "test"]), "group"])
    train = labeled[(labeled["split"] == "train") & ~labeled["group"].isin(protected)]
    if train["target"].nunique() < 2:
        return None, {"status": "unmeasured", "reason": "both_real_training_classes_required",
                      "training_sources": int(train["group"].nunique())}
    encoders = set(labeled["encoder"])
    if len(encoders) != 1:
        raise ValueError("Mixed encoder vectors in the noise experiment. Rebuild audio embeddings together.")
    targets = train["target"].to_numpy()
    group_sizes = Counter(zip(train["target"], train["group"]))
    class_sizes = Counter(label for label, _ in group_sizes)
    weights = np.array([1 / (group_sizes[(label, group)] * class_sizes[label])
                        for label, group in zip(targets, train["group"])])
    weights *= len(train) / weights.sum()
    vectors = _vectors(train)
    scaler = StandardScaler().fit(vectors, sample_weight=weights)
    classifier = LogisticRegression(random_state=config.seed, max_iter=500)
    classifier.fit(scaler.transform(vectors), targets, sample_weight=weights)
    head = NoiseHead(next(iter(encoders)), scaler.mean_, scaler.scale_, classifier.coef_[0], float(classifier.intercept_[0]))
    if not evaluate:
        return head, {}
    report = binary_noise_metrics(test["target"].tolist(), (head.predict(_vectors(test)) >= 0.5).astype(int).tolist()
                                  if not test.empty else [])
    report.update(training_sources=int(train["group"].nunique()), test_sources=int(test["group"].nunique()),
                  training_windows=len(train), test_windows=len(test), encoder=head.encoder)
    return head, report


def rule_flags(row: Mapping, config: ProjectConfig) -> list[str]:
    """Provide independent wind/rain and low-quality flags."""
    settings = config.audio
    flags = []
    if (row["spectral_flatness"] >= settings.noise_flatness_min
            and row["low_frequency_ratio"] >= settings.noise_low_frequency_min):
        flags.append("possible_wind_or_rain")
    if row["snr_db"] < settings.snr_floor_db:
        flags.append("low_quality")
    return flags


def biological_windows(windows: pd.DataFrame, head: NoiseHead | None, config: ProjectConfig) -> pd.Series:
    """Select biological or overlap windows, falling back to signal rules without a noise head."""
    if head is not None:
        if set(windows["encoder"]) != {head.encoder}:
            raise ValueError("Noise head encoder differs from cached window encoder")
        return pd.Series(head.predict(_vectors(windows)) >= 0.5, index=windows.index)
    return pd.Series(
        [row["silence_ratio"] < 1 and "possible_wind_or_rain" not in rule_flags(row, config)
         for row in windows.to_dict("records")],
        index=windows.index, dtype=bool,
    )


def predict_noise(
    windows: pd.DataFrame, head: NoiseHead, config: ProjectConfig, species_scores: SPECIES_SCORES | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Score windows and export recording-level biological evidence."""
    if windows.empty:
        return windows.copy(), []
    if set(windows["encoder"]) != {head.encoder}:
        raise ValueError("Noise head encoder differs from cached window encoder")
    predicted = windows.copy()
    predicted["p_biological"] = head.predict(_vectors(windows))
    predicted["p_noise"] = 1 - predicted["p_biological"]
    flags, kinds, evidence_scores = [], [], []
    for row in predicted.to_dict("records"):
        opinions = rule_flags(row, config)
        scores = (species_scores or {}).get((row["id"], int(row["window_index"])), {})
        strong_species = sorted((value for value in scores.values()
                                 if config.audio.species_overlap_probability <= value <= 1), reverse=True)
        species_overlap = len(strong_species) >= 2
        biological = row["p_biological"] >= 0.5
        if biological and "possible_wind_or_rain" in opinions:
            opinions.append("classifier_rule_disagreement")
        overlap = species_overlap or (biological and bool(row["overlap_candidate"])
                                      and "possible_wind_or_rain" not in opinions)
        if overlap:
            opinions.append("species_overlap" if species_overlap else "concurrent_band_onsets")
        flags.append(opinions)
        kinds.append("overlap" if overlap else "biological" if biological else "noise")
        evidence_scores.append(strong_species[1] if species_overlap else
                               row["p_biological"] if biological else row["p_noise"])
    predicted["rule_flags"], predicted["kind"] = flags, kinds
    predicted["evidence_score"] = evidence_scores
    summary = []
    for record_id, group in predicted.groupby("id", sort=False):
        biological = group["kind"] != "noise"
        segments = [AudioSegment(start_s=row["start_s"], end_s=row["end_s"], kind=row["kind"],
                                 score=row["evidence_score"])
                    .model_dump(exclude_none=True) for row in group.to_dict("records")]
        summary.append({"id": record_id, "event_id": group.iloc[0]["event_id"],
                        "biological_fraction": float(biological.mean()),
                        "biological_windows": [int(i) for i in group.loc[biological, "window_index"]],
                        "evidence": {"audio_segments": segments}})
    return predicted, summary


def white_noise(wave: np.ndarray, snr_db: float, generator: np.random.Generator) -> np.ndarray:
    """Add zero-mean white noise with the requested signal-to-noise power ratio."""
    perturbation = generator.standard_normal(len(wave))
    perturbation -= perturbation.mean()
    noise_rms = np.sqrt(np.mean(perturbation**2))
    signal_rms = np.sqrt(np.mean(np.asarray(wave, dtype=np.float64)**2))
    if not noise_rms or not signal_rms:
        return wave.copy()
    return (wave + perturbation * (signal_rms / noise_rms * 10 ** (-snr_db / 20))).astype(np.float32)


def degradation_report(rows: Sequence[ManifestRow], head: NoiseHead | None, config: ProjectConfig,
                       *, quality_only: bool = False) -> dict:
    """Measure quality and probability on up to 20 held-out BirdCLEF sources."""
    if head is None and not quality_only:
        return {"status": "unmeasured", "reason": "missing_real_noise_head", "clips": 0, "conditions": []}
    candidates = [row for row in rows if row.split == "test" and (_target(row) == 1 or (
        head is None and quality_only and row.source_dataset == "fixture:birdclef-2024" and row.label
    ))]
    generator = np.random.default_rng(config.seed)
    candidates.sort(key=lambda row: row.id)
    generator.shuffle(candidates)
    examples = []
    seen = set()
    for row in candidates:
        group = _source_group(row)
        if group in seen:
            continue
        try:
            wave, _ = load_audio(ROOT / row.path)
        except (OSError, ValueError, RuntimeError):
            continue
        examples.append(wave)
        seen.add(group)
        if len(examples) == 20:
            break
    if not examples:
        return {"status": "unmeasured", "reason": "missing_heldout_audio", "clips": 0, "conditions": []}
    encoder = None if head is None else load_encoder(config, head.encoder)
    conditions = []
    for snr in (None, 20, 10, 5):
        estimated, probabilities = [], []
        noise_generator = np.random.default_rng(config.seed)
        for wave in examples:
            sample = wave if snr is None else white_noise(wave, snr, noise_generator)
            estimated.append(audio_quality(sample, config.audio)["snr_db"])
            if encoder is not None:
                windows = [padded for _, _, padded in iter_windows(sample, config.audio)]
                vectors, _ = encode_windows(encoder, windows, config.audio.batch_size, head.encoder)
                probabilities.append(float(head.predict(vectors).mean()))
        conditions.append({"added_snr_db": snr, "estimated_snr_db": float(np.mean(estimated)),
                           "mean_p_biological": float(np.mean(probabilities)) if probabilities else None})
    return {"status": "quality_only" if head is None else "measured",
            "fixture": any(row.source_dataset.startswith("fixture:") for row in candidates),
            "clips": len(examples), "conditions": conditions}


def run_noise(config: ProjectConfig, *, degradation: bool = False, quality_only: bool = False) -> dict:
    """Read finished window artifacts and publish noise evidence plus held-out metrics."""
    rows = manifest_audio(config)
    windows = cached_windows(config, rows)
    head, report = fit_noise_classifier(windows, rows, config) if not windows.empty else (
        None, {"status": "unmeasured", "reason": "missing_pretrained_window_embeddings"}
    )
    if head is not None:
        head.save(config.paths.heads / "audio_noise.json")
        decisions, recordings = predict_noise(windows, head, config)
        atomic_write(config.paths.cache / "quality" / "audio_noise.parquet",
                     lambda temporary: decisions.to_parquet(temporary, index=False))
        save_json(config.paths.outputs / "audio_evidence.json", {"status": "measured", "recordings": recordings})
    else:
        save_json(config.paths.outputs / "audio_evidence.json", {"status": "unmeasured", "recordings": []})
    diagnostic = degradation_report(rows, head, config, quality_only=quality_only) if degradation else None
    save_audio_evaluation(config, report, diagnostic)
    LOG.info("Audio noise held-out report %s", json.dumps(report, sort_keys=True))
    if diagnostic:
        LOG.info("Audio degradation %s on %s clips", diagnostic["status"], diagnostic["clips"])
        for condition in diagnostic["conditions"]:
            LOG.info("Added SNR %s dB | estimated SNR %.2f dB | mean biological probability %s",
                     condition["added_snr_db"], condition["estimated_snr_db"], condition["mean_p_biological"])
    return report


def main() -> None:
    """Fit, evaluate and optionally degrade held-out audio."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degradation", action="store_true")
    parser.add_argument("--quality-only", action="store_true", help="Allow signal-only diagnostics on the demo fixture")
    args = parser.parse_args()
    configure_logging()
    run_noise(get_config(), degradation=args.degradation or args.quality_only, quality_only=args.quality_only)


if __name__ == "__main__":
    main()
