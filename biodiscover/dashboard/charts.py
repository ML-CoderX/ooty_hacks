"""Plot saved scores and summarize the currently visible observation roster."""

from __future__ import annotations

from collections import Counter
import math

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .data import Filters, View

STATE_COLORS = {"known": "#287eb3", "novel": "#9f57b7", "noise": "#a5a8af", "ambiguous": "#d88736"}
PALETTE = px.colors.qualitative.Alphabet


def projection(view: View) -> go.Figure | None:
    """Plot the saved event coordinates with model outcomes and candidate groups."""
    saved = view.data.artifacts.get("coordinates")
    if not isinstance(saved, pd.DataFrame) or not {"event_id", "x", "y"} <= set(saved):
        return None
    points = saved.loc[saved["event_id"].astype(str).isin(view.events)].dropna(subset=["x", "y"]).copy()
    if points.empty:
        return None
    for key in ("state", "species", "novelty_score", "cluster_id"):
        points[key] = points["event_id"].astype(str).map(lambda event: view.events[event].get(key))
    points["species"] = points["species"].fillna("No known species")
    points["cluster_id"] = points["cluster_id"].fillna(-1)
    points["group"] = points.apply(lambda row: (
        row["species"] if row["state"] == "known" else
        f"Novel · cluster {int(row['cluster_id'])}" if row["state"] == "novel" and row["cluster_id"] >= 0
        else row["state"].title()
    ), axis=1)
    palette = {label: PALETTE[i % len(PALETTE)] for i, label in enumerate(sorted(points["group"].unique()))}
    palette.update({"Noise": STATE_COLORS["noise"], "Ambiguous": STATE_COLORS["ambiguous"], "Novel": STATE_COLORS["novel"]})
    figure = px.scatter(points, x="x", y="y", color="group", symbol="state",
                        symbol_map={"novel": "diamond", "known": "circle", "noise": "circle-open", "ambiguous": "cross"},
                        color_discrete_map=palette, hover_name="event_id",
                        hover_data={"species": True, "novelty_score": ":.2f", "state": True, "group": False,
                                    "cluster_id": True},
                        labels={"x": "Axis 1" if view.data.stub else "UMAP 1",
                                "y": "Axis 2" if view.data.stub else "UMAP 2", "group": "Class or cluster"})
    figure.update_traces(marker={"size": 9, "opacity": 0.82})
    figure.update_layout(height=450)
    return figure


def event_context(view: View) -> pd.DataFrame:
    """Join filtered event records to distinct site, habitat and date combinations."""
    items = pd.DataFrame.from_records(list(view.events.values()))
    if items.empty:
        return pd.DataFrame(columns=["event_id", "species", "state", "eco_plausibility", "site_id", "habitat", "date"])
    records = view.media[["event_id", "site_id", "habitat", "date"]].drop_duplicates()
    return items.merge(records, on="event_id", how="left")


def _summarize_context(events: pd.DataFrame, column: str) -> dict[str, dict]:
    groups = {}
    valid = events.dropna(subset=[column]).drop_duplicates(["event_id", column])
    for value, group in valid.groupby(column, sort=True):
        counts = Counter(group.loc[group["state"].eq("known"), "species"].dropna())
        total = sum(counts.values())
        shannon = -sum((n / total) * math.log(n / total) for n in counts.values()) if total else 0
        groups[str(value)] = {"events": len(group), "species_counts": dict(counts), "richness": len(counts),
                              "shannon": shannon, "novelty_rate": float(group["state"].eq("novel").mean())}
    return groups


def biodiversity(view: View) -> dict:
    """Use the saved full-roster summary or reduce visible counts after filtering."""
    published = view.data.artifacts.get("diversity")
    if (view.filters == Filters() and isinstance(published, dict)
            and published.get("events") == len(view.events)
            and {"by_site", "by_habitat", "cooccurrence"} <= set(published)):
        return published
    events = event_context(view)
    by_site = _summarize_context(events, "site_id")
    by_habitat = _summarize_context(events, "habitat")
    species = sorted({label for group in by_site.values() for label in group["species_counts"]})
    incidence = [set(group["species_counts"]) for group in by_site.values()]
    counts = [[sum(a in site and b in site for site in incidence) for b in species] for a in species]
    return {"by_site": by_site, "by_habitat": by_habitat,
            "cooccurrence": {"unit": "site", "species": species, "matrix": counts}}


def heatmap(values, columns, rows, *, scale: str, label: str) -> go.Figure:
    """Create a labelled heatmap from a saved or filtered tabulation."""
    figure = go.Figure(go.Heatmap(z=values, x=list(columns), y=list(rows), colorscale=scale,
                                 colorbar={"title": label}, hoverongaps=False))
    figure.update_layout(height=max(300, min(630, 130 + 22 * len(rows))), margin={"t": 20})
    return figure
