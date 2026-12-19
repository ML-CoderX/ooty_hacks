"""Ecological context and observation plausibility."""

from collections.abc import Sequence
import json
import math
from statistics import mean

import pandas as pd

from .adaption_knowledge import PRIOR_WEIGHT
from .config import ProjectConfig
from .schema import ManifestRow


def ecological_plausibility(
    species: str | None, event: Sequence[ManifestRow], references: Sequence[ManifestRow],
    *, config: ProjectConfig | None = None,
) -> float:
    """Compare observed habitat and season with train evidence and optional weak priors."""
    usable = [row for row in event if not row.synthetic_pairing]
    if not species or not usable:
        return 0.5
    matching = [row for row in references if row.label == species and row.split == "train" and not row.synthetic_pairing]
    evidence = []
    for row in usable:
        for field in ("habitat", "season", "site_id"):
            reference = {getattr(item, field) for item in matching} - {None}
            obs = getattr(row, field)
            if obs and reference:
                evidence.append(0.8 if obs in reference else 0.3)
        heights = [item.altitude_m for item in matching if item.altitude_m is not None]
        if heights and row.altitude_m is not None:
            delta = min(abs(row.altitude_m - height) for height in heights)
            evidence.append(0.2 + 0.6 * math.exp(-delta / 500))
    baseline = mean(evidence) if evidence else 0.5
    if config is None or not config.adaption.enabled:
        return baseline
    path = config.paths.data / "habitat_table.csv"
    if not path.is_file():
        return baseline
    try:
        facts = pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")
    except (OSError, ValueError):
        return baseline
    supports = []
    for fact in facts:
        if fact.get("species") != species or fact.get("source") != "adaption" or fact.get("verified", "").casefold() != "false":
            continue
        for row in usable:
            field = fact.get("field")
            observed = row.habitat if field == "habitat" else row.season if field == "active_season" else None
            if observed and observed.casefold() in fact.get("value", "").casefold():
                supports.append(1.0)
            elif field == "altitude_range" and row.altitude_m is not None:
                try:
                    altitude = json.loads(fact["value"])
                    if altitude["min_m"] <= row.altitude_m <= altitude["max_m"]:
                        supports.append(1.0)
                except (KeyError, ValueError, TypeError):
                    continue
    return (1 - PRIOR_WEIGHT) * baseline + PRIOR_WEIGHT * mean(supports) if supports else baseline
