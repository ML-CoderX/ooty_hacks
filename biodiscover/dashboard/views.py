"""Render the observation, ecology, uncertainty and cluster review views."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from .charts import STATE_COLORS, biodiversity, event_context, heatmap, projection
from .data import FIGURES, STATES, View, alternatives, missing_message, queue_for, visible_clusters
from .media_views import audio_player, number, show_thumb
from .review import apply_review

METRICS = (
    ("Known top-1 accuracy", ("known_species_recognition", "fused", "top_1"), "accuracy"),
    ("Novelty AUROC", ("unknown_detection", "auroc"), "novelty_auroc"),
    ("Novelty recall", ("unknown_detection", "recall_at_5pct_fpr"), "recall_at_5pct_fpr"),
    ("Fused gain", ("multimodal_integration", "fused_gain_over_best_single"), "fused_gain"),
    ("Cluster ARI", ("clustering_quality", "without_ssl", "ari"), "cluster_ari"),
)


def _figure(view: View, key: str) -> None:
    filename, command = FIGURES[key]
    path = view.data.figure(key)
    if path is None:
        st.info(f"{filename} is unavailable. Run {command}.")
    else:
        try:
            st.image(str(path), use_container_width=True)
        except (OSError, ValueError):
            st.info(f"Could not open {filename}. Run {command} to regenerate it.")


def _metric(data: dict, fields: tuple[str, ...], fallback: str):
    value = data
    for name in fields:
        value = value.get(name) if isinstance(value, dict) else None
    return value.get("value") if isinstance(value, dict) else value if value is not None else data.get(fallback)


def overview(view: View) -> None:
    """Show filtered event counts and the published run-wide diagnostics."""
    st.subheader("Observation counts")
    states = Counter(item["state"] for item in view.events.values())
    for column, state in zip(st.columns(4), STATES):
        column.metric(state.title(), states[state])
    counts = Counter(row["species"] for row in view.events.values() if row.get("species"))
    st.subheader("Recognised species")
    if counts:
        frame = pd.DataFrame(counts.most_common(), columns=["Species", "Events"])
        st.plotly_chart(px.bar(frame, x="Species", y="Events"), key="recognised_species", use_container_width=True)
    else:
        st.info("No known species match the filters.")
    st.subheader("Headline evaluation")
    st.caption("Run-wide metrics. Top-1 scores the ranked species candidates. The observation counts show the final decisions.")
    metrics = view.data.artifacts.get("metrics")
    if isinstance(metrics, dict):
        fpr = _metric(metrics, ("system", "readme_evidence", "evaluation_protocol", "fpr_percent"), "fpr_percent")
        for column, (label, keys, fallback) in zip(st.columns(5), METRICS):
            if fallback == "recall_at_5pct_fpr" and isinstance(fpr, (int, float)):
                label = f"Recall at {fpr:g}% FPR"
            column.metric(label, number(_metric(metrics, keys, fallback)))
    else:
        st.info(view.data.errors.get("metrics", missing_message("metrics")))
    st.subheader("Data audit")
    audit = view.data.artifacts.get("audit")
    audit_rows = (audit.get("manifest_rows") or audit.get("rows_out")) if isinstance(audit, dict) else None
    if not isinstance(audit, dict) or (audit_rows is not None and audit_rows != len(view.data.media)):
        st.info("No matching audit for this manifest. Run python -m src.ingest.build --dataset demo for a real-data audit.")
    else:
        st.caption("Run-wide ingest audit")
        st.metric("Duplicates removed", audit.get("duplicates_removed", "—"))
        rates = audit.get("missing_value_rates") or {}
        if rates:
            st.dataframe(pd.DataFrame(list(rates.items()), columns=["Column", "Missing rate"]),
                         hide_index=True, use_container_width=True)
        else:
            st.caption("Missing-value rates were unavailable for this run.")


def _details(row: dict, key: str) -> None:
    st.write(row.get("explanation") or "Explanation unavailable. Run python -m src.pipeline --stage explain.")
    top = row.get("top_k_final") or row.get("top_k")
    if isinstance(top, str):
        try:
            top = json.loads(top)
        except ValueError:
            top = None
    if isinstance(top, (list, tuple)) and top:
        ordered = pd.DataFrame(top)
        if {"species", "prob"} <= set(ordered):
            figure = px.bar(ordered.iloc[::-1], x="prob", y="species", orientation="h",
                            labels={"prob": "Probability", "species": "Species"}, range_x=[0, 1])
            st.plotly_chart(figure, use_container_width=True, key=f"top_k_{key}")
    else:
        st.caption("No known-species candidates were saved for this view.")
    st.markdown("**Quality scores**")
    quality = row.get("quality") or {}
    if isinstance(quality, dict) and quality:
        st.dataframe([{"Measure": key.replace("_", " "), "Value": value} for key, value in quality.items()
                      if value is not None], hide_index=True, use_container_width=True)
    else:
        st.caption("No quality measures were saved.")
    with st.expander("Evidence breakdown"):
        breakdown = row.get("evidence_breakdown")
        if breakdown:
            st.json(breakdown, expanded=False)
        else:
            st.info("Run python -m src.pipeline --stage explain to publish the evidence breakdown.")


def species_recognition(view: View) -> None:
    """Show a selectable decision table and precomputed alternative views."""
    st.subheader("Predictions")
    if not view.events:
        st.info("No predictions match the filters.")
        return
    table = pd.DataFrame([{
        "Event": key, "Species": item.get("species") or "—", "Confidence": item.get("confidence"),
        "State": item["state"], "Modalities used": ", ".join(item.get("modalities_used", [])),
        "Audio weight": (item.get("modality_weights") or {}).get("audio"),
        "Image weight": (item.get("modality_weights") or {}).get("image"),
        "Eco plausibility": item.get("eco_plausibility"),
    } for key, item in view.events.items()])
    selected = st.dataframe(table, hide_index=True, use_container_width=True, on_select="rerun",
                            selection_mode="single-row", key="species_table")
    positions = selected.selection.rows
    chosen = st.selectbox("Event detail", list(view.events), key="species_detail")
    if positions and positions[0] < len(table):
        chosen = str(table.iloc[positions[0]]["Event"])
    item = view.events[chosen]
    st.subheader("Decision evidence")
    st.caption(f"{chosen} · {item.get('species') or 'No known species'} · {item['state'].title()}")
    alternate = alternatives(view.data, chosen)
    if alternate:
        arm = st.radio("Precomputed what-if", ["Fused", *alternate], horizontal=True,
                       format_func=lambda name: name.title() + (" only" if name != "Fused" else ""),
                       key=f"ablation_{chosen}")
        if arm == "Fused":
            _details(item, chosen)
        else:
            changed = alternate[arm]
            st.write(f"{changed.get('species') or 'No known species'} · "
                     f"{changed.get('state') or 'State unavailable'} · confidence {number(changed.get('confidence'))}")
            _details(changed, f"{chosen}_{arm}")
    else:
        st.caption(view.data.errors.get("ablation", missing_message("ablation")))
        _details(item, chosen)


def unknown_clusters(view: View) -> None:
    """Show filtered projection geometry, cluster groups and representative media."""
    st.subheader("Event projection")
    figure = projection(view)
    if figure is not None:
        if view.data.stub:
            st.caption("Synthetic fixture layout")
        st.plotly_chart(figure, use_container_width=True, key="cluster_umap")
    elif "coordinates" not in view.data.artifacts:
        st.info(view.data.errors.get("coordinates", missing_message("coordinates")))
    else:
        st.info("No saved projection coordinates match these filters.")
    st.subheader("Candidate clusters")
    clusters = visible_clusters(view)
    if not clusters:
        st.info("No clusters match these filters." if view.data.clusters else missing_message("clusters"))
        return
    st.dataframe([{
        "Cluster": row["cluster_id"], "Size": row.get("size"), "Visible members": len(set(row["member_event_ids"]) & view.events.keys()),
        "Mean novelty": row.get("mean_novelty"), "Sites": ", ".join(row.get("sites", [])),
        "Artifact": bool(row.get("environmental_artifact")), "Status": row.get("status"),
    } for row in clusters], use_container_width=True, hide_index=True)
    groups = {item["cluster_id"]: item for item in clusters}
    selected = st.selectbox("Cluster detail", list(groups), key="cluster_detail")
    group = groups[selected]
    st.subheader("Representative media")
    if group.get("environmental_artifact"):
        st.warning("Environmental artifact · " + ", ".join(group.get("artifact_reasons", [])))
    visible = set(group.get("representative_ids", ())) & view.events.keys()
    if not visible:
        st.info("The saved representatives are outside the current filters.")
    image_rows = view.rows("image", visible).head(6)
    for start in range(0, len(image_rows), 3):
        for column, image in zip(st.columns(3), image_rows.iloc[start:start + 3].to_dict("records")):
            with column:
                show_thumb(view, image, size=(260, 150))
                st.caption(image["event_id"])
    recordings = view.rows("audio", visible).head(6)
    if not recordings.empty:
        by_id = {row["id"]: row for row in recordings.to_dict("records")}
        chosen = st.selectbox("Representative recording", list(by_id), key="representative_recording")
        audio_player(view.data.media_path(by_id[chosen]))


def ecology_view(view: View) -> None:
    """Show observed diversity, site association, plausibility and trends."""
    st.subheader("Richness and Shannon diversity")
    report = biodiversity(view)
    if "diversity" not in view.data.artifacts:
        st.caption(missing_message("diversity"))
    elif report is not view.data.artifacts["diversity"]:
        st.caption("Counts reflect the filtered observations.")
    site_rows = pd.DataFrame.from_dict(report["by_site"], orient="index").rename_axis("Site").reset_index()
    for column, label, key in zip(st.columns(2), ("Site", "Habitat"), ("by_site", "by_habitat")):
        with column:
            summary = pd.DataFrame.from_dict(report[key], orient="index").rename_axis(label).reset_index()
            if not summary.empty:
                st.plotly_chart(px.bar(summary, x=label, y="richness", hover_data=["shannon", "events"]),
                                key=f"richness_{key}", use_container_width=True)
                st.dataframe(summary[[label, "richness", "shannon", "events"]], hide_index=True, use_container_width=True)
            else:
                st.info(f"No observed {label.lower()} groups are available.")
    st.subheader("Site co-occurrence")
    matrix = report["cooccurrence"]
    labels = matrix.get("species", [])
    if labels:
        st.plotly_chart(heatmap(matrix["matrix"], labels, labels, scale="Blues", label="Sites"),
                        key="cooccurrence", use_container_width=True)
    else:
        st.info("No known species with site metadata match the filters.")
    st.subheader("Species–habitat plausibility")
    events = event_context(view)
    if {"species", "habitat", "eco_plausibility"} <= set(events):
        known = events.loc[events["state"].eq("known")].dropna(subset=["species", "habitat", "eco_plausibility"])
        known = known.drop_duplicates(["event_id", "species", "habitat"])
        plausible = known.pivot_table(index="species", columns="habitat", values="eco_plausibility", aggfunc="mean")
        if not plausible.empty:
            st.plotly_chart(heatmap(plausible.values, plausible.columns, plausible.index, scale="Viridis", label="Mean plausibility"),
                            key="plausibility", use_container_width=True)
        else:
            st.info("No known events have both habitat and plausibility values.")
    st.subheader("Ecological surprises")
    surprise = [{"Event": key, "Species": item.get("species"), "Plausibility": item.get("eco_plausibility")}
                for key, item in view.events.items() if item.get("eco_surprise")]
    if surprise:
        st.dataframe(surprise, hide_index=True, use_container_width=True)
    else:
        st.caption("No visible events are flagged as ecological surprises.")
    st.subheader("Novelty rate by site")
    if not site_rows.empty:
        st.plotly_chart(px.bar(site_rows, x="Site", y="novelty_rate", hover_data=["events"], range_y=[0, 1]),
                        key="site_novelty", use_container_width=True)
    else:
        st.info("No visible events have site metadata.")
    st.subheader("Observations over time")
    dated = events.dropna(subset=["date"]).drop_duplicates(["event_id", "date"])
    if not dated.empty:
        trend = dated.groupby(["date", "state"], as_index=False).size()
        st.plotly_chart(px.line(trend, x="date", y="size", color="state", color_discrete_map=STATE_COLORS, markers=True),
                        key="daily_trends", use_container_width=True)
    else:
        st.caption("No timestamps are available for these events.")


def confidence_view(view: View) -> None:
    """Show filtered confidence and queue data alongside saved evaluation plots."""
    st.subheader("Confidence by state")
    events = pd.DataFrame(list(view.events.values()))
    if not events.empty:
        st.plotly_chart(px.histogram(events, x="confidence", color="state", nbins=16, barmode="overlay",
                                     color_discrete_map=STATE_COLORS), use_container_width=True, key="confidence_histogram")
    else:
        st.info("No confidence scores match the filters.")
    for column, key, label in zip(st.columns(2), ("reliability", "selective"),
                                  ("Reliability diagram", "Selective prediction")):
        with column:
            st.subheader(label)
            st.caption("Published evaluation")
            _figure(view, key)
    st.subheader("Investigation queue")
    queue = queue_for(view)
    if not queue.empty:
        st.dataframe(queue, hide_index=True, use_container_width=True)
        st.download_button("Download filtered queue", queue.to_csv(index=False), file_name="investigation_queue.csv",
                           mime="text/csv")
    else:
        st.info("No queued events match the filters." if "queue" in view.data.artifacts else missing_message("queue"))


def _review(root: Path, action: str, cluster: int, **values) -> None:
    try:
        apply_review(root, action, cluster, **values)
    except Exception as exc:
        st.error(f"{action.title()} failed for cluster {cluster}. {exc}")
    else:
        st.session_state["activate_live_view"] = True
        st.session_state["review_notice"] = f"{action.title()} saved for cluster {cluster} in outputs_live/."
        st.rerun()


def adaptation_view(view: View) -> None:
    """Expose explicit review actions and the saved history for visible candidates."""
    st.subheader("Unnamed candidates")
    unnamed = [item for item in visible_clusters(view) if item.get("status") == "unnamed"]
    if unnamed:
        st.dataframe([{"Cluster": item["cluster_id"], "Size": item.get("size"), "Artifact": item.get("environmental_artifact", False)}
                      for item in unnamed], hide_index=True, use_container_width=True)
        items = {item["cluster_id"]: item for item in unnamed}
        selected = st.selectbox("Candidate to review", list(items), key="review_candidate")
        disabled = view.data.stub
        if disabled:
            st.caption("Review actions become available after real prediction and clustering.")
        else:
            st.caption("Changes are saved to outputs_live/. The submitted outputs and model files are kept separate.")
        st.subheader("Review actions")
        with st.form("promote_cluster"):
            name = st.text_input("Species name")
            reviewer = st.text_input("Reviewer name")
            promote = st.form_submit_button("Promote", disabled=disabled or bool(items[selected].get("environmental_artifact")))
        if promote:
            _review(view.data.root, "promote", selected, name=name, reviewer=reviewer)
        with st.form("merge_clusters"):
            others = [key for key in items if key != selected]
            other = st.selectbox("Merge with cluster", others, index=0 if others else None)
            merge = st.form_submit_button("Merge", disabled=disabled or not others)
        if merge:
            _review(view.data.root, "merge", selected, other=other)
        with st.form("reject_cluster"):
            reason = st.text_input("Reason for rejection")
            reject = st.form_submit_button("Reject", disabled=disabled)
        if reject:
            _review(view.data.root, "reject", selected, reason=reason)
    else:
        st.info("No unnamed candidates match the filters.")

    st.subheader("Adaptation log")
    history = view.data.artifacts.get("adaptation")
    visible_ids = {item["cluster_id"] for item in visible_clusters(view)}
    if isinstance(history, list):
        entries = [item for item in history if item.get("cluster_id") in visible_ids
                   or set(item.get("reviewed_events") or ()) & view.events.keys()]
        if entries:
            st.json(entries, expanded=False)
        else:
            st.caption("No reviewed events match the filters.")
    else:
        st.info(missing_message("adaptation"))
    st.subheader("Before and after promotion")
    _figure(view, "adaptation")
    receipts = view.data.artifacts.get("adaption")
    if isinstance(receipts, list) and receipts:
        with st.expander("Run-wide Adaption receipts"):
            st.json(receipts, expanded=False)
