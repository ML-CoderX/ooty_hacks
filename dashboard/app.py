"""Streamlit review console for Beyond the Canopy output artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

def run_dashboard(paths: RunPaths | None = None) -> None:
    """Render local artifacts and allow explicit cluster review and promotion."""
    import altair as alt
    import pandas as pd
    import streamlit as st
    from PIL import Image, ImageDraw, ImageOps

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.adaption_stage import ACTION_LABELS
    from src.io import key, read_json
    from src.pipeline import RunPaths
    from src.promotion import promote
    from src.schema import STATES, group_events, read_manifest

    paths = paths or RunPaths()
    st.set_page_config(page_title="Beyond the Canopy", layout="wide")
    st.title("Beyond the Canopy")
    st.caption("Wildlife evidence and candidate groups for field review")
    try:
        events = group_events(read_manifest(paths.manifest))
        predictions = read_json(paths.outputs / "predictions.json")
        clusters = read_json(paths.outputs / "clusters.json")
        reviews = {row["event_id"]: row for row in read_json(paths.outputs / "adaption_log.json")}
        changes = read_json(paths.outputs / "adaptation_log.json")
    except (OSError, ValueError) as exc:
        st.warning(str(exc))
        st.code("python -m src.pipeline --demo --offline", language="bash")
        return
    observations, discovery, evaluation = st.tabs(["Observations", "Discovery", "Evaluation"])
    with observations:
        state_filter = st.multiselect("Outcome state", STATES, default=list(STATES))
        selected = sorted([row for row in predictions if row["state"] in state_filter],
                          key=lambda row: (-row["investigation_priority"], row["event_id"]))
        st.dataframe(pd.DataFrame([{
            "Event": row["event_id"], "State": row["state"], "Species": row["species"],
            "Priority": row["investigation_priority"], "Confidence": row["confidence"],
            "Synthetic pairing": any(item["synthetic_pairing"] for item in events[row["event_id"]]),
        } for row in selected]), hide_index=True, use_container_width=True)
        if selected:
            index = {row["event_id"]: row for row in selected}
            event_id = st.selectbox("Inspect event", list(index))
            row = index[event_id]
            st.write(row["explanation"])
            st.json({key: row[key] for key in ("quality", "modality_weights", "eco_plausibility",
                                              "novelty_score", "top_k", "conflict")}, expanded=False)
            if event_id in reviews:
                review = reviews[event_id]
                st.write(ACTION_LABELS[review["review"]["action"]])
                st.caption(f"Adaption review · {review['mode']} · {review['review']['evidence_key']}")
            for record in events[event_id]:
                media = paths.root / record["path"]
                if not media.is_file():
                    continue
                if record["modality"] == "audio":
                    st.audio(str(media))
                else:
                    try:
                        with Image.open(media) as handle:
                            image = ImageOps.exif_transpose(handle).convert("RGB")
                        renderer = ImageDraw.Draw(image)
                        for box in row["evidence"]["image_boxes"]:
                            if box["record_id"] != record["id"]:
                                continue
                            points = tuple(value * dimension for value, dimension in zip(box["xyxy"], image.size * 2))
                            renderer.rectangle(points, outline="#ffe35a", width=3)
                            renderer.text(points[:2], box["label"], fill="#ffe35a", stroke_width=1,
                                          stroke_fill="#171717")
                        st.image(image, caption=record["id"], width=560)
                    except (OSError, ValueError):
                        st.caption(f"Image unavailable for {record['id']}.")
            if row["evidence"]["audio_segments"]:
                st.dataframe(row["evidence"]["audio_segments"], hide_index=True)
    with discovery:
        plot_path = paths.outputs / "cluster_projection.json"
        points = read_json(plot_path) if plot_path.is_file() else []
        if points:
            frame = pd.DataFrame(points)
            chart = alt.Chart(frame).mark_circle(size=85).encode(
                x=alt.X("x:Q", title="Principal component 1"),
                y=alt.Y("y:Q", title="Principal component 2"),
                color=alt.Color("cluster_id:N", title="Cluster"),
                tooltip=["event_id", "modality", "cluster_id"],
            ).properties(height=250).facet(column="modality:N").resolve_scale(x="independent", y="independent")
            st.altair_chart(chart, use_container_width=True)
        if clusters:
            st.dataframe(clusters, hide_index=True)
        else:
            st.info("No candidate groups in this run.")
        available = {item["cluster_id"]: item for item in clusters if item["status"] == "unnamed"}
        if available:
            cluster_id = st.selectbox("Review cluster", list(available))
            members = [event for event in available[cluster_id]["member_event_ids"] if events[event][0]["split"] == "unlabeled"]
            if members:
                with st.form("promotion"):
                    checked = st.multiselect("Verified exemplars", members)
                    name = st.text_input("Species name")
                    submitted = st.form_submit_button("Promote reviewed cluster")
                if submitted:
                    try:
                        promote(paths, cluster_id, name, checked)
                    except (ValueError, OSError) as exc:
                        st.error(str(exc))
                    else:
                        st.rerun()
        st.subheader("Class growth history")
        st.json(changes, expanded=False)
    with evaluation:
        grading = paths.outputs / "metrics.md"
        metrics_path = paths.outputs / "legacy_metrics.json"
        if grading.is_file():
            st.markdown(grading.read_text(encoding="utf-8"))
        elif not metrics_path.is_file():
            st.info("Run python evaluate.py for grading results or python -m src.evaluate --legacy for this prototype.")
        else:
            metrics = read_json(metrics_path)
            if metrics.get("prediction_fingerprint") != key(predictions):
                st.info("Predictions changed. Run python -m src.evaluate --legacy to refresh results.")
            else:
                st.subheader("Held-out test")
                st.dataframe(pd.DataFrame(metrics["primary"].items(), columns=["Metric", "Value"]).astype(str),
                             hide_index=True)
                st.json({name: value for name, value in metrics.items() if name != "primary"}, expanded=False)


if __name__ == "__main__":
    if "--legacy" in sys.argv:
        run_dashboard()
    else:
        project = Path(__file__).resolve().parents[1] / "biodiscover"
        sys.path.insert(0, str(project))
        from dashboard.app import cli

        cli()
