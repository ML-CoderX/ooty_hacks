"""Export standalone Biodiscover review figures from saved dashboard inputs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from textwrap import shorten, wrap

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from dashboard.charts import biodiversity, projection
from dashboard.data import STATES, apply_filters, file_version, load_dashboard
from dashboard.media import SEGMENT_COLORS, audio_segments, mel_data, segment_kind
from src.schema import atomic_write


def _save(figure, path: Path) -> Path:
    try:
        atomic_write(path, lambda temporary: figure.savefig(temporary, dpi=150))
    finally:
        plt.close(figure)
    return path


def _richness(groups: dict, dimension: str, folder: Path, subtitle: str) -> Path:
    labels = list(groups)
    counts = [groups[label]["richness"] for label in labels]
    figure, axis = plt.subplots(figsize=(8, max(3.3, 1.5 + 0.34 * len(labels))), layout="constrained")
    if labels:
        axis.barh(labels, counts, color="#397c9c")
        axis.invert_yaxis()
    else:
        axis.text(.5, .5, "No observations with metadata", ha="center", transform=axis.transAxes)
    axis.set(title=f"Species richness by {dimension}{subtitle}", xlabel="Observed species")
    return _save(figure, folder / f"richness_by_{dimension}.png")


def _queue(view, folder: Path, subtitle: str) -> Path:
    from dashboard.data import queue_for

    records = queue_for(view).head(10).to_dict("records")
    figure, axis = plt.subplots(figsize=(12, max(3, 1.75 + len(records) * .55)), layout="constrained")
    axis.set_title(f"Investigation queue{subtitle}", loc="left", pad=15)
    axis.axis("off")
    if records:
        cells = [[shorten(row["event_id"], 34, placeholder="…"), row["state"], f"{row['priority']:.3f}",
                  "\n".join(wrap(str(row["top_reasons"]), 62))] for row in records]
        table = axis.table(cellText=cells, colLabels=["Event", "State", "Priority", "Top reasons"],
                           colWidths=[0.22, 0.10, 0.10, 0.58], cellLoc="left", bbox=[0, 0, 1, 0.98])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for (i, _), cell in table.get_celld().items():
            if i == 0:
                cell.set_facecolor("#dceaf2")
    else:
        axis.text(.5, .5, "No published queue rows", ha="center", transform=axis.transAxes)
    return _save(figure, folder / "investigation_queue.png")


def _spectrograms(view, folder: Path, subtitle: str) -> list[Path]:
    paths = []
    audio = view.rows("audio").to_dict("records")
    for state in STATES:
        for row in audio:
            item = view.events[row["event_id"]]
            if item["state"] != state:
                continue
            path = view.data.media_path(row)
            try:
                times, frequencies, power = mel_data(path, file_version(path))
            except (OSError, ValueError, RuntimeError, ImportError) as exc:
                print(f"Skipping unusable recording {row['id']} ({exc})")
                continue
            only = sum(candidate["event_id"] == row["event_id"] for candidate in audio) == 1
            segments = audio_segments(item, row["id"], view.data.artifacts.get("audio_evidence"), only_recording=only)
            figure, axis = plt.subplots(figsize=(8, 3.8), layout="constrained")
            im = axis.pcolormesh(times, frequencies, power, cmap="viridis", shading="auto", vmin=-80, vmax=0)
            kinds = set()
            for segment in segments:
                start = float(segment["start_s"])
                end = min(float(segment["end_s"]), float(times[-1]))
                if end > start:
                    kind = segment_kind(segment)
                    axis.axvspan(start, end, alpha=.36, color=SEGMENT_COLORS[kind],
                                 label=kind.title() if kind not in kinds else None)
                    kinds.add(kind)
            if kinds:
                axis.legend(loc="upper right")
            figure.colorbar(im, ax=axis, label="dB")
            axis.set(title=f"{state.title()} · {row['event_id']}{subtitle}", xlabel="Seconds", ylabel="Mel-band centre (Hz)")
            paths.append(_save(figure, folder / f"spectrogram_{state}.png"))
            break
    return paths


def export_figures(root: Path, folder: Path) -> list[Path]:
    """Write standalone HTML and PNG snapshots without launching Streamlit."""
    data = load_dashboard(root)
    if not data.predictions or data.media.empty:
        raise ValueError("Run python -m src.pipeline --stub before exporting dashboard figures.")
    view = apply_filters(data)
    summary = biodiversity(view)
    subtitle = " · synthetic fixture" if data.stub else ""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    figure = projection(view)
    if figure is not None:
        figure.update_layout(title="Event projection" + subtitle)
        path = folder / "cluster_umap.html"
        atomic_write(path, lambda temporary: figure.write_html(str(temporary), include_plotlyjs=True))
        paths.append(path)
    else:
        print("Run python -m src.pipeline --stage cluster to export the event projection.")
    for dimension in ("site", "habitat"):
        paths.append(_richness(summary[f"by_{dimension}"], dimension, folder, subtitle))
    paths.append(_queue(view, folder, subtitle))
    paths.extend(_spectrograms(view, folder, subtitle))
    return paths


def main() -> None:
    """Export the unfiltered dashboard snapshot to the configured output folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(os.environ.get("BIODISCOVER_DASHBOARD_ROOT", PROJECT)))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = args.output or args.project / "outputs" / "figures" / "dashboard_static"
    try:
        files = export_figures(args.project.resolve(), folder)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"Dashboard export failed. {exc}\n")
    print(f"Exported {len(files)} dashboard files to {folder}")
    for path in files:
        print(path.name)


if __name__ == "__main__":
    main()
