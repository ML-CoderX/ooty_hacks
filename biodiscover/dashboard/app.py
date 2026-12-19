"""Placeholder dashboard for browsing generated Biodiscover artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st


def main() -> None:
    """Preview output files while the full dashboard is under development."""
    st.set_page_config(page_title="Biodiscover")
    st.title("Biodiscover")
    outputs = Path(__file__).resolve().parents[1] / "outputs"
    path = outputs / "predictions.json"
    if not path.is_file():
        st.info("Run python -m src.pipeline --stub to generate preview data.")
        return
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload["stub"]:
        st.info("Synthetic preview data")
    predictions = payload["predictions"]
    event = st.selectbox("Event", predictions, format_func=lambda item: item["event_id"])
    if event:
        st.json(event)


if __name__ == "__main__":
    main()
