"""Render audio and camera evidence from the selected manifest records."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from .data import View, file_version
from .media import PREVIEW_SECONDS, annotated_frame, audio_segments, segment_kind, spectrogram, thumbnail

PAGE_SIZE = 24
BADGE_COLORS = {"known": "green", "novel": "violet", "noise": "gray", "ambiguous": "orange"}
MEDIA_ERRORS = (OSError, ValueError, RuntimeError, ImportError, Image.DecompressionBombError)


def number(value, *, percent: bool = False) -> str:
    """Format an optional saved number."""
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):.0%}" if percent else f"{float(value):.2f}"


def audio_player(path: Path) -> None:
    """Display one manifest-backed audio file or a friendly missing-media message."""
    if path.is_file():
        mime = {".ogg": "audio/ogg", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".m4a": "audio/mp4"}.get(
            path.suffix.casefold(), "audio/wav")
        st.audio(str(path), format=mime)
    else:
        st.info(f"Audio file unavailable. Restore {path.name} from the acquisition source in the manifest.")


def show_thumb(view: View, row: dict, *, size=(350, 210)) -> None:
    """Load only a currently visible image into the gallery."""
    path = view.data.media_path(row)
    try:
        st.image(thumbnail(path, file_version(path), size), use_container_width=True)
    except MEDIA_ERRORS:
        st.info(f"Image unavailable · {path.name}")


def acoustic_signals(view: View) -> None:
    """Show the selected recording, its mel preview and saved segment evidence."""
    st.subheader("Recordings")
    rows = view.rows("audio")
    if rows.empty:
        st.info("No recordings match these filters.")
        return
    by_id = {row["id"]: row for row in rows.to_dict("records")}
    chosen = st.selectbox("Recording", list(by_id), key="acoustic_recording",
                          format_func=lambda key: f"{by_id[key]['event_id']} · {key}")
    row = by_id[chosen]
    item = view.events[row["event_id"]]
    path = view.data.media_path(row)
    count = int((view.data.media["event_id"].eq(row["event_id"]) & view.data.media["modality"].eq("audio")).sum())
    segments = audio_segments(item, chosen, view.data.artifacts.get("audio_evidence"), only_recording=count == 1)
    summary = next((entry for entry in (view.data.artifacts.get("audio_evidence") or {}).get("recordings", [])
                    if entry.get("id") == chosen), {})
    tally = Counter(map(segment_kind, segments))
    biological = summary.get("biological_fraction")
    if biological is None and segments:
        biological = (tally["biological"] + tally["overlap"]) / len(segments)
    if biological is None and count == 1:
        biological = item.get("quality", {}).get("audio_biological_fraction")
    noise = tally["noise"] / len(segments) if segments else (1 - biological if biological is not None else None)
    snr = summary.get("snr_db", item.get("quality", {}).get("audio_snr_db"))
    for column, label, value, percent in zip(
        st.columns(3), ("Biological fraction", "Noise fraction", "SNR (dB)" if count == 1 or "snr_db" in summary else "Event SNR (dB)"),
        (biological, noise, snr), (True, True, False),
    ):
        column.metric(label, number(value, percent=percent))
    st.subheader("Mel-spectrogram")
    try:
        st.plotly_chart(spectrogram(path, segments), use_container_width=True, key="recording_mel")
        st.caption(f"First {PREVIEW_SECONDS} seconds at most. Overlays use the saved recording evidence.")
    except MEDIA_ERRORS as exc:
        st.info(f"Spectrogram unavailable for {path.name} ({exc}). Check the recording and install requirements.txt.")
    audio_player(path)
    st.subheader("Detected segments")
    if segments:
        st.dataframe([{**segment, "kind": segment_kind(segment)} for segment in segments],
                     hide_index=True, use_container_width=True)
    else:
        st.info("No recording-level segments were published. Run python -m src.noise, then rerun prediction and explanation.")


def _frame_summary(prediction: dict, record_id: str) -> tuple:
    inputs = prediction.get("explanation_inputs") or {}
    frame = next((item for item in inputs.get("image_frames", []) if item.get("record_id") == record_id), {})
    quality = prediction.get("quality") or {}
    empty = frame.get("empty")
    if empty is None and prediction.get("modalities_used") == ["image"] and prediction["state"] == "noise":
        empty = True
    return (frame.get("blur", quality.get("image_blur")), frame.get("occlusion", quality.get("image_occlusion")),
            frame.get("animal_probability", inputs.get("image_animal_probability")), empty)


def camera_traps(view: View) -> None:
    """Show up to 24 camera thumbnails and a single annotated detail."""
    st.subheader("Camera gallery")
    images = view.rows("image")
    if images.empty:
        st.info("No camera frames match these filters.")
        return
    pages = (len(images) + PAGE_SIZE - 1) // PAGE_SIZE
    page = st.number_input("Gallery page", min_value=1, max_value=pages, value=1, step=1,
                           key=f"gallery_page_{pages}") if pages > 1 else 1
    frame = images.iloc[(page - 1) * PAGE_SIZE:page * PAGE_SIZE]
    st.caption(f"Page {page} of {pages} · {len(images)} frames")
    for i in range(0, len(frame), 4):
        for column, row in zip(st.columns(4), frame.iloc[i:i + 4].to_dict("records")):
            with column:
                show_thumb(view, row)
                item = view.events[row["event_id"]]
                st.badge(f"{item['state'].title()} · {number(item.get('confidence'), percent=True)}",
                         color=BADGE_COLORS[item["state"]])
                if st.button(f"View {row['id']}", key=f"camera_{row['id']}"):
                    st.session_state["camera_selection"] = row["id"]

    selected = st.session_state.get("camera_selection")
    if selected not in set(frame["id"]):
        selected = frame.iloc[0]["id"]
    row = frame.loc[frame["id"].eq(selected)].iloc[0].to_dict()
    item = view.events[row["event_id"]]
    st.subheader("Frame detail")
    st.caption(f"{row['id']} · {row['event_id']}")
    blur, occlusion, animal, empty = _frame_summary(item, row["id"])
    columns = st.columns(4)
    for column, label, value in zip(columns, ("Blur score", "Occlusion", "Animal probability", "Empty-frame flag"),
                                    (number(blur), number(occlusion), number(animal),
                                     "Not recorded" if empty is None else "Flagged" if empty else "Clear")):
        column.metric(label, value)
    boxes = item.get("evidence", {}).get("image_boxes", [])
    path = view.data.media_path(row)
    try:
        st.image(annotated_frame(path, boxes, row["id"]), use_container_width=True)
    except MEDIA_ERRORS:
        st.info(f"Could not open {path.name}. Restore the file listed in the manifest.")
    saved = [box for box in boxes if box.get("record_id") == row["id"]]
    if saved:
        st.dataframe([{"Species": box.get("label"), "Score": box.get("score"), "Bounds": str(box.get("xyxy"))}
                      for box in saved], hide_index=True, use_container_width=True)
    else:
        st.caption("This frame has no published tile boxes.")
