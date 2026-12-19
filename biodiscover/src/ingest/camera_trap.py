"""Camera-trap batches indexed by their local labels CSV."""

from pathlib import Path

import pandas as pd

from .base import DatasetAdapter
from .common import label_text, manifest_frame, media_row, renamed_columns, safe_relative, text_or_none

BACKGROUND_CLASSES = frozenset({"empty", "background", "blank", "no animal", "no_animal"})


class CameraTrapAdapter(DatasetAdapter):
    """Read subset labels and represent empty frames as image background."""

    def build_manifest(self) -> pd.DataFrame:
        """Preserve native image classes, capture metadata and sequence IDs."""
        folder = self.config.paths.data / "raw" / "images"
        source = folder / "labels.csv"
        if not source.is_file():
            raise FileNotFoundError(f"Missing camera-trap index {source}. Run scripts/download_data.py.")
        frame = renamed_columns(pd.read_csv(source, dtype=str))
        if not {"path", "label"}.issubset(frame.columns):
            raise ValueError(f"{source} requires a path and a label")
        rows = []
        for record in frame.to_dict("records"):
            filename = text_or_none(record["path"])
            if filename is None:
                raise ValueError(f"Missing image path in {source}")
            path = Path(filename)
            if not path.is_absolute():
                path = folder / safe_relative(filename)
            label = label_text(record["label"])
            dataset = text_or_none(record.get("source_dataset")) or "ena24"
            sequence = text_or_none(record.get("sequence_id")) or text_or_none(record.get("seq_id"))
            rows.append(media_row(
                path, dataset, filename, "image", "noise:image" if label in BACKGROUND_CLASSES else label,
                "unlabeled" if label is None else "train",
                site_id=record.get("site_id"), timestamp=record.get("timestamp"),
                lat=record.get("lat"), lon=record.get("lon"), altitude_m=record.get("altitude_m"),
                habitat=record.get("habitat"), season=record.get("season"),
                quality_flags=[f"camera_sequence:{dataset}:{sequence}"] if sequence else [],
            ))
        return manifest_frame(rows)
