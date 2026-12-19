"""Render representative audio spectrograms with overlaid window evidence."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "cache" / "quality" / "mpl"))
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audio import manifest_audio, quality_path
from src.audio_signal import SAMPLE_RATE, load_audio, mel_spectrogram
from src.config import ROOT, ProjectConfig, get_config
from src.logging_utils import configure_logging, get_logger
from src.schema import atomic_write

LOG = get_logger(__name__)
COLORS = {"biological": "#37d9a0", "noise": "#ff955d", "overlap": "#df9afa",
          "low quality": "#ffe176", "concurrent onset candidate": "#cea2e8"}


def _select(config: ProjectConfig, maximum: int) -> list[tuple[str, str, list[dict]]]:
    quality = pd.read_parquet(quality_path(config))
    windows = quality[quality["scope"] == "window"]
    source = config.paths.outputs / "audio_evidence.json"
    payload = json.loads(source.read_text(encoding="utf-8")) if source.is_file() else {}
    evidence = {row["id"]: row["evidence"]["audio_segments"] for row in payload.get("recordings", [])}
    valid = {row.id for row in manifest_audio(config)}
    buckets = defaultdict(list)
    for record_id, rows in windows.groupby("id"):
        if record_id not in valid:
            continue
        segments = evidence.get(record_id, [])
        kinds = [part["kind"] for part in segments]
        low_quality = rows["snr_db"].lt(config.audio.snr_floor_db)
        if "overlap" in kinds:
            category = "overlap"
        elif kinds and kinds.count("noise") > len(kinds) / 2:
            category = "noisy"
        elif low_quality.any():
            category = "low quality"
        elif kinds:
            category = "clean biological"
        elif rows["overlap_candidate"].fillna(False).any():
            category = "concurrent onset candidate"
        else:
            category = "unclassified"
        if not segments:
            segments = [{"start_s": row.start_s, "end_s": row.end_s, "kind": "low quality"}
                        for row in rows.loc[low_quality].itertuples()]
            segments += [{"start_s": row.start_s, "end_s": row.end_s, "kind": "concurrent onset candidate"}
                         for row in rows.loc[rows["overlap_candidate"].fillna(False)].itertuples()]
        buckets[category].append((record_id, category, segments))
    interleaved = zip_longest(*(buckets[key] for key in sorted(buckets)))
    return [entry for batch in interleaved for entry in batch if entry is not None][:maximum]


def make_spectrograms(config: ProjectConfig, maximum: int = 20) -> list[Path]:
    """Write up to the requested number of audio evidence PNGs."""
    paths = {row.id: ROOT / row.path for row in manifest_audio(config)}
    outputs = []
    for record_id, category, segments in _select(config, maximum):
        try:
            wave, _ = load_audio(paths[record_id])
        except (OSError, ValueError, RuntimeError) as exc:
            LOG.warning("Skipping spectrogram for %s (%s)", record_id, type(exc).__name__)
            continue
        mel, frequencies = mel_spectrogram(wave)
        db = 10 * np.log10(np.maximum(mel, max(float(mel.max()), 1e-10) * 1e-8) / max(float(mel.max()), 1e-10))
        times = (np.arange(mel.shape[1]) * 320 + 512) / SAMPLE_RATE
        if len(times) == 1:
            times[0] = len(wave) / (2 * SAMPLE_RATE)
        figure, axes = plt.subplots(figsize=(9, 3.4), layout="constrained")
        plot = axes.pcolormesh(times, frequencies, db, cmap="magma", shading="auto", vmin=-75, vmax=0)
        figure.colorbar(plot, ax=axes, label="Relative power (dB)")
        for segment in segments:
            axes.axvspan(segment["start_s"], segment["end_s"], color=COLORS[segment["kind"]], alpha=0.21)
        if segments:
            kinds = sorted({segment["kind"] for segment in segments})
            axes.legend(handles=[Patch(facecolor=COLORS[kind], alpha=0.7, label=kind) for kind in kinds],
                        loc="upper right", fontsize=8)
        axes.set(title=f"{record_id} · {category}", xlabel="Time (s)", ylabel="Frequency (Hz)",
                 xlim=(0, len(wave) / SAMPLE_RATE), yscale="log")
        target = config.paths.figures / "spectrograms" / f"{record_id}.png"
        try:
            atomic_write(target, lambda path: figure.savefig(path, dpi=135))
        finally:
            plt.close(figure)
        outputs.append(target)
    LOG.info("Wrote %s mel spectrograms to %s", len(outputs), config.paths.figures / "spectrograms")
    return outputs


def main() -> None:
    """Render representative spectrograms from locally generated evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    configure_logging()
    make_spectrograms(get_config(), args.limit)


if __name__ == "__main__":
    main()
