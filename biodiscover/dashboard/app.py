"""Placeholder dashboard for browsing generated Biodiscover artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


def adaption_panel(outputs: Path) -> None:
    """Display sponsor run receipts and facts awaiting review."""
    st.subheader("Adaption")
    path = outputs / "adaption_log.json"
    if path.is_file():
        entries = json.loads(path.read_text(encoding="utf-8"))
        rows = [{
            "Stage": row["stage"], "Action": row.get("action"), "Mode": row["mode"], "Status": row["status"],
            "Dataset": row.get("dataset_id"), "Run": row.get("run_id"),
            "Estimated credits": (row.get("estimate") or {}).get("credits"), "Used credits": row.get("credits_used"),
            "Quality before": row.get("quality_before"), "Quality after": row.get("quality_after"),
        } for row in entries if row.get("stage")]
        if rows:
            st.dataframe(rows, hide_index=True)
    else:
        st.info("No Adaption run receipts yet.")
    st.subheader("Unverified facts")
    review = outputs / "adaption_review.csv"
    if review.is_file():
        rows = pd.read_csv(review)
        if not rows.empty:
            st.dataframe(rows.loc[rows["verified"].astype(str).str.casefold().eq("false")], hide_index=True)
        else:
            st.info("No facts reached the review queue.")
    else:
        st.info("No review file yet.")
    cluster_path = outputs / "clusters.json"
    if cluster_path.is_file():
        clusters = json.loads(cluster_path.read_text(encoding="utf-8")).get("clusters", [])
        profiles = [{"Cluster": row["cluster_id"], "Species": row.get("name"), **row["adaption_profile"]}
                    for row in clusters if row.get("adaption_profile")]
        if profiles:
            st.subheader("Unverified promoted-cluster profiles")
            st.dataframe(profiles, hide_index=True)
    metrics = outputs / "diagnostics.json"
    if metrics.is_file():
        effect = json.loads(metrics.read_text(encoding="utf-8")).get("adaption_effect")
        if effect:
            st.subheader("Image prototype ablation")
            st.json(effect, expanded=False)


def main() -> None:
    """Preview output files while the full dashboard is under development."""
    st.set_page_config(page_title="Biodiscover")
    st.title("Biodiscover")
    outputs = Path(__file__).resolve().parents[1] / "outputs"
    observations, adaptation = st.tabs(["Observations", "Adaptation"])
    with observations:
        path = outputs / "predictions.json"
        if not path.is_file():
            st.info("Run python -m src.pipeline --stub to generate preview data.")
        else:
            with path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
            if payload["stub"]:
                st.info("Synthetic preview data")
            predictions = payload["predictions"]
            event = st.selectbox("Event", predictions, format_func=lambda item: item["event_id"])
            if event:
                st.json(event)
    with adaptation:
        adaption_panel(outputs)


if __name__ == "__main__":
    main()
