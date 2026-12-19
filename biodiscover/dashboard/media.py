"""Load the requested media previews and render saved audio/image evidence."""

from __future__ import annotations

from collections.abc import Iterable
from io import BytesIO
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

from .data import file_version

SEGMENT_COLORS = {"biological": "#168062", "noise": "#a8a9b5", "overlap": "#cf752d"}
PREVIEW_SECONDS = 120


@st.cache_data(show_spinner=False, max_entries=64)
def mel_data(path: Path, version: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a bounded mel-spectrogram preview for one requested audio file."""
    import librosa

    sample_rate, hop, fft = 16000, 256, 1024
    wave, _ = librosa.load(str(path), sr=sample_rate, mono=True, duration=PREVIEW_SECONDS)
    if not wave.size:
        raise ValueError("The recording has no audio samples.")
    padded = np.pad(wave, (0, max(0, fft - wave.size)))
    mels = librosa.feature.melspectrogram(y=padded, sr=sample_rate, hop_length=hop, n_fft=fft, n_mels=64)
    if not np.any(mels):
        decibels = np.full_like(mels, -80)
    else:
        decibels = librosa.power_to_db(mels, ref=np.max)
    seconds = np.arange(mels.shape[1]) * hop / sample_rate
    frames = seconds <= wave.size / sample_rate
    return seconds[frames], librosa.mel_frequencies(n_mels=64, fmax=sample_rate / 2), decibels[:, frames]


def audio_segments(prediction: dict, record_id: str, evidence: dict | None = None,
                   *, only_recording: bool = True) -> list[dict]:
    """Prefer recording-level segments and avoid overlaying another recording's time offsets."""
    if isinstance(evidence, dict):
        for row in evidence.get("recordings", []):
            if row.get("id") == record_id:
                return row.get("evidence", {}).get("audio_segments", [])
    saved = prediction.get("evidence", {}).get("audio_segments", [])
    explicit = [segment for segment in saved if segment.get("record_id") == record_id]
    return explicit or (saved if only_recording and not any(s.get("record_id") for s in saved) else [])


def segment_kind(segment: dict) -> str:
    """Use the segment kind with a compatible fallback for older labels."""
    kind = segment.get("kind")
    if kind in SEGMENT_COLORS:
        return kind
    label = str(segment.get("label") or "").strip().casefold()
    if label.startswith("noise:") or label in {"rain", "wind", "__noise__", "noise", "silence", "background"}:
        return "noise"
    return "overlap" if label == "overlap" else "biological"


def spectrogram(path: Path, segments: Iterable[dict]) -> go.Figure:
    """Build an interactive mel plot with color-coded, time-aligned evidence."""
    seconds, hertz, power = mel_data(path, file_version(path))
    figure = go.Figure(go.Heatmap(x=seconds, y=hertz, z=power, colorscale="Viridis",
                                  colorbar={"title": "dB"}, hovertemplate="%{x:.2f} s · %{y:.0f} Hz"))
    kinds = set()
    for segment in segments:
        start = max(0, float(segment["start_s"]))
        end = min(float(seconds[-1]), float(segment["end_s"]))
        if end <= start:
            continue
        kind = segment_kind(segment)
        figure.add_vrect(x0=start, x1=end, fillcolor=SEGMENT_COLORS[kind], opacity=0.28, line_width=0)
        kinds.add(kind)
    for kind, color in SEGMENT_COLORS.items():
        if kind in kinds:
            figure.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=kind.title(),
                                        marker={"color": color, "symbol": "square"}))
    figure.update_layout(xaxis_title="Seconds", yaxis_title="Mel-band centre (Hz)", height=390,
                         legend={"orientation": "h", "y": 1.1}, margin={"l": 55, "r": 20, "t": 20, "b": 50})
    return figure


@st.cache_data(show_spinner=False, max_entries=160)
def thumbnail(path: Path, version: tuple[int, int], size: tuple[int, int] = (350, 210)) -> bytes:
    """Decode and resize a single manifest-backed image."""
    with Image.open(path) as original:
        picture = ImageOps.exif_transpose(original).convert("RGB")
        picture.thumbnail(size, Image.Resampling.LANCZOS)
        output = BytesIO()
        picture.save(output, format="JPEG", quality=83)
        return output.getvalue()


def annotated_frame(path: Path, boxes: Iterable[dict], record_id: str) -> bytes:
    """Overlay recorded normalized tile bounds for the selected camera frame."""
    raw = thumbnail(path, file_version(path), (1100, 780))
    with Image.open(BytesIO(raw)) as opened:
        picture = opened.convert("RGB")
    draw = ImageDraw.Draw(picture)
    width, height = picture.size
    for box in boxes:
        if box.get("record_id") != record_id:
            continue
        coords = box.get("xyxy")
        if not coords and all(box.get(k) is not None for k in ("x", "y", "w", "h")):
            x, y, w, h = (box[k] for k in ("x", "y", "w", "h"))
            coords = (x, y, x + w, y + h)
        if not coords or len(coords) != 4:
            continue
        x0, y0, x1, y1 = [max(0, min(dimension - 1, int(value * dimension)))
                          for value, dimension in zip(coords, (width, height, width, height))]
        draw.rectangle((x0, y0, x1, y1), outline="#39ddae", width=max(1, width // 270))
        label = f"{box.get('label', 'Tile')} {box.get('score', 0):.2f}"
        draw.text((x0 + 3, y0 + 3), label, fill="white", stroke_width=2, stroke_fill="#16252b")
    output = BytesIO()
    picture.save(output, format="PNG")
    return output.getvalue()
