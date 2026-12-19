"""Training-only ecological context and conservative plausibility scores."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from src.schema import NOISE, ManifestRow


def fit_profiles(rows: list[ManifestRow]) -> dict[str, list[ManifestRow]]:
    """Index ecological context from nonsynthetic training rows only."""
    profiles: dict[str, list[ManifestRow]] = defaultdict(list)
    for row in rows:
        if row["split"] == "train" and row["label"] not in (None, NOISE) and not row["synthetic_pairing"]:
            profiles[row["label"]].append(row)
    return dict(profiles)


def plausibility(
    species: str | None, event: list[ManifestRow], profiles: dict[str, list[ManifestRow]],
) -> tuple[float, str]:
    """Compare habitat, season, site, location and elevation with observed training context."""
    history = profiles.get(species or "", [])
    if not history or any(row["synthetic_pairing"] for row in event):
        return 0.5, "Ecological context unavailable or synthetic"
    evidence: dict[str, list[float]] = defaultdict(list)
    for row in event:
        for field in ("habitat", "season", "site_id"):
            references = {item[field] for item in history if item[field] is not None}
            if references and row[field] is not None:
                evidence[field].append(0.8 if row[field] in references else 0.3)
        altitudes = [item["altitude_m"] for item in history if item["altitude_m"] is not None]
        if altitudes and row["altitude_m"] is not None:
            difference = min(abs(row["altitude_m"] - altitude) for altitude in altitudes)
            evidence["elevation"].append(float(0.2 + 0.6 * np.exp(-difference / 500)))
        coordinates = [(item["lat"], item["lon"]) for item in history
                       if item["lat"] is not None and item["lon"] is not None]
        if coordinates and row["lat"] is not None and row["lon"] is not None:
            reference = np.radians(coordinates)
            latitude, longitude = np.radians([row["lat"], row["lon"]])
            arc = np.sin((reference[:, 0] - latitude) / 2) ** 2 + (
                np.cos(latitude) * np.cos(reference[:, 0]) *
                np.sin((reference[:, 1] - longitude) / 2) ** 2
            )
            distance = 12_742 * np.arcsin(np.sqrt(np.clip(arc.min(), 0, 1)))
            evidence["location"].append(float(0.2 + 0.6 * np.exp(-distance / 500)))
    if not evidence:
        return 0.5, "No comparable ecological metadata"
    return float(np.mean([np.mean(values) for values in evidence.values()])), (
        "Training context compared on " + ", ".join(sorted(evidence))
    )
