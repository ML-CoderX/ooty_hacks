"""Cluster novel biological evidence in each encoder's feature space."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

from src.io import key
from src.schema import MODALITIES, Cluster, ManifestRow, Prediction


def discover(
    predictions: list[Prediction], vectors: dict[str, dict[str, np.ndarray]],
    events: dict[str, list[ManifestRow]], settings: dict[str, Any],
) -> tuple[list[Cluster], list[dict[str, Any]]]:
    """Discover dense groups and return a separate display projection."""
    clusters: list[Cluster] = []
    plot = []
    for modality in MODALITIES:
        candidates = sorted(
            (item for item in predictions if item["state"] == "novel" and
             vectors.get(item["event_id"]) and modality == max(
                 vectors[item["event_id"]], key=lambda name: (item["modality_weights"][name], name),
             )),
            key=lambda item: item["event_id"],
        )
        if not candidates:
            continue
        data = np.stack([vectors[item["event_id"]][modality] for item in candidates])
        xy = np.zeros((len(data), 2))
        if len(data) > 1 and np.unique(data, axis=0).shape[0] > 1:
            pca = PCA(n_components=min(2, len(data), data.shape[1]), svd_solver="full")
            projection = pca.fit_transform(data)
            xy[:, :projection.shape[1]] = projection
        groups = DBSCAN(eps=settings["cluster_distance"], min_samples=settings["cluster_min_events"],
                        metric="cosine").fit_predict(data)
        for group in sorted(set(groups) - {-1}):
            indices = np.flatnonzero(groups == group)
            items = [candidates[index] for index in indices]
            members = [item["event_id"] for item in items]
            cluster_id = int(key([modality, members])[:12], 16)
            patches = data[indices]
            centroid = patches.mean(axis=0)
            ranked = sorted(range(len(items)), key=lambda i: (-float(patches[i] @ centroid), members[i]))
            context = [row for member in members for row in events[member]]
            for item in items:
                item["cluster_id"] = cluster_id
                item["investigation_priority"] = round(min(1, item["investigation_priority"] + 0.15), 6)
            clusters.append({
                "cluster_id": cluster_id, "size": len(members), "member_event_ids": members,
                "centroid_2d": xy[indices].mean(axis=0).round(6).tolist(),
                "mean_novelty": round(float(np.mean([item["novelty_score"] for item in items])), 6),
                "sites": sorted({row["site_id"] for row in context if row["site_id"]}),
                "habitats": sorted({row["habitat"] for row in context if row["habitat"]}),
                "representative_ids": [members[i] for i in ranked[:3]], "status": "unnamed", "name": None,
            })
        for item, coordinates in zip(candidates, xy):
            plot.append({"event_id": item["event_id"], "modality": modality,
                         "cluster_id": item["cluster_id"], "x": round(float(coordinates[0]), 6),
                         "y": round(float(coordinates[1]), 6)})
    return sorted(clusters, key=lambda item: item["cluster_id"]), plot
