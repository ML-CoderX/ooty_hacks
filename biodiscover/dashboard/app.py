"""Display Biodiscover observations and evidence in Streamlit."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import streamlit as st

from dashboard.data import MODALITIES, STATES, Filters, apply_filters, file_version, load_dashboard, missing_message
from dashboard.media import mel_data, thumbnail
from dashboard.media_views import acoustic_signals, camera_traps
from dashboard.review import live_matches
from dashboard.views import adaptation_view, confidence_view, ecology_view, overview, species_recognition, unknown_clusters

TABS = ("Overview", "Species recognition", "Acoustic signals", "Camera traps", "Unknown clusters",
        "Biodiversity and ecology", "Confidence and priorities", "Adaptation")
VIEWS = (overview, species_recognition, acoustic_signals, camera_traps, unknown_clusters,
         ecology_view, confidence_view, adaptation_view)


def project_root() -> Path:
    """Find the artifacts for the configured dashboard instance."""
    return Path(os.environ.get("BIODISCOVER_DASHBOARD_ROOT", PROJECT)).resolve()


def sidebar_filters(data) -> Filters:
    """Create the shared event filters in a single sidebar."""
    with st.sidebar:
        st.header("Filters")
        states = st.multiselect("State", STATES, key="filter_state")
        species = st.multiselect("Species", sorted({item.get("species") or "No known species"
                                                    for item in data.predictions.values()}), key="filter_species")
        sites = st.multiselect("Site", sorted(data.media["site_id"].dropna().unique()), key="filter_site")
        habitats = st.multiselect("Habitat", sorted(data.media["habitat"].dropna().unique()), key="filter_habitat")
        modalities = st.multiselect("Modality available", MODALITIES, key="filter_modality",
                                    help="When both are selected, an event must have both kinds of media.")
        confidence = st.slider("Confidence", 0.0, 1.0, (0.0, 1.0), step=0.01, key="filter_confidence")
        clusters = st.multiselect("Cluster ID", sorted({item.get("cluster_id", -1) for item in data.predictions.values()}),
                                  format_func=lambda value: "Unclustered" if value == -1 else str(value), key="filter_cluster")
        timestamps = data.media["date"].dropna()
        if timestamps.empty:
            picked = st.date_input("Date range (UTC)", value=(), disabled=True, key="filter_dates")
        else:
            picked = st.date_input("Date range (UTC)", value=(), min_value=timestamps.min(), max_value=timestamps.max(),
                                   key="filter_dates")
        bounds = (picked[0], picked[-1]) if picked else None
    return Filters(tuple(states), tuple(species), tuple(sites), tuple(habitats), tuple(modalities),
                   confidence, tuple(clusters), bounds)


def main(root: Path | None = None) -> None:
    """Render all tabs from the submitted or explicitly selected live copy."""
    st.set_page_config(page_title="Biodiscover", layout="wide")
    root = root or project_root()
    live = live_matches(root)
    if st.session_state.pop("activate_live_view", False):
        st.session_state["live_view"] = True
    with st.sidebar:
        use_live = st.toggle("View live review copy", disabled=not live, key="live_view")
    data = load_dashboard(root, root / "outputs_live" if use_live and live else None)
    st.title("Biodiscover")
    audit = data.artifacts.get("audit")
    if data.stub:
        st.warning("Stub outputs · synthetic demonstration data")
    elif isinstance(audit, dict) and audit.get("dataset") == "real":
        st.caption("Real wildlife media · recordings and camera-trap images are independent observations.")
    if use_live and live:
        st.info("Viewing the live review copy in outputs_live/.")
    if notice := st.session_state.pop("review_notice", None):
        st.success(notice)
    for key in ("manifest", "predictions"):
        if key in data.errors:
            st.error(data.errors[key])
    if data.media.empty and "manifest" not in data.errors:
        st.info(missing_message("manifest"))
    if "predictions" not in data.artifacts and "predictions" not in data.errors:
        st.info(missing_message("predictions"))
    view = apply_filters(data, sidebar_filters(data))
    st.caption(f"{len(view.events)} of {len(data.predictions)} events")
    for tab, render in zip(st.tabs(TABS), VIEWS):
        with tab:
            render(view)


def self_test(root: Path) -> None:
    """Read and validate the dashboard sources and decode sample media without a server."""
    import librosa  # noqa: F401
    from PIL import Image
    from src import adapt, schema

    data = load_dashboard(root)
    if data.errors:
        raise ValueError(" ".join(data.errors.values()))
    if not data.predictions:
        raise FileNotFoundError(missing_message("predictions"))
    if data.media.empty:
        raise FileNotFoundError(missing_message("manifest"))
    schema.validate_predictions(list(data.predictions.values()))
    schema.validate_manifest(data.media.drop(columns="date"))
    expected = set(data.media["event_id"])
    if expected != set(data.predictions):
        raise ValueError("The predictions and manifest contain different event rosters.")
    if not callable(adapt.promote_cluster):
        raise ValueError("Class promotion is unavailable.")
    for name in ("reliability", "selective", "adaptation"):
        if path := data.figure(name):
            with Image.open(path) as figure:
                figure.verify()
    samples = apply_filters(data)
    for modality in MODALITIES:
        rows = samples.rows(modality)
        if rows.empty:
            continue
        for row in rows.to_dict("records"):
            path = data.media_path(row)
            if not path.is_file():
                continue
            try:
                preview = mel_data if modality == "audio" else thumbnail
                preview(path, file_version(path))
            except (OSError, ValueError, RuntimeError, Image.DecompressionBombError):
                continue
            break
        else:
            raise ValueError(f"No {modality} files in the manifest could be opened for a preview.")
    print(f"Dashboard self-test passed for {len(data.predictions)} events and {len(data.artifacts)} loaded artifacts.")


def cli() -> None:
    """Start the Streamlit view or run the headless validation command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()
    if args.self_test:
        try:
            self_test(project_root())
        except (OSError, ValueError, ImportError, RuntimeError) as exc:
            parser.exit(1, f"Dashboard self-test failed. {exc}\n")
    else:
        main()


if __name__ == "__main__":
    cli()
