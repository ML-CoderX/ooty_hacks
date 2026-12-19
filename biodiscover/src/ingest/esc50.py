"""Allowlisted environmental background audio from ESC-50."""

import pandas as pd

from .base import DatasetAdapter
from .common import label_text, manifest_frame, media_row, renamed_columns, safe_relative, text_or_none

NOISE_CLASSES = frozenset({
    "rain", "wind", "thunderstorm", "water_drops", "crackling_fire", "engine",
    "helicopter", "chainsaw", "airplane", "train", "sea_waves",
})


class ESC50Adapter(DatasetAdapter):
    """Read the provider metadata and retain only the approved noise classes."""

    def build_manifest(self) -> pd.DataFrame:
        """Emit noise-prefixed labels and retain provider fold provenance."""
        directory = self.config.paths.data / "raw" / "esc50"
        source = directory / "meta" / "esc50.csv"
        if not source.is_file():
            raise FileNotFoundError(f"Missing ESC-50 metadata {source}. Run scripts/download_data.py.")
        frame = renamed_columns(pd.read_csv(source, dtype=str))
        if not {"path", "label"}.issubset(frame.columns):
            raise ValueError(f"{source} requires filename and category columns")
        rows = []
        for record in frame.to_dict("records"):
            label = label_text(record["label"])
            if label not in NOISE_CLASSES:
                continue
            filename = text_or_none(record["path"])
            if filename is None:
                raise ValueError(f"Missing filename in {source}")
            path = directory / "audio" / safe_relative(filename)
            fold = text_or_none(record.get("fold"))
            flags = [f"esc50_fold:{fold}"] if fold else []
            source_clip = text_or_none(record.get("src_file"))
            if source_clip:
                flags.append(f"esc50_source_clip:{source_clip}")
            rows.append(media_row(path, "esc50", filename, "audio", f"noise:{label}", quality_flags=flags))
        return manifest_frame(rows)
