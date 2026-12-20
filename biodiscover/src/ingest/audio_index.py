"""Read attributed recordings from a local audio index."""

from pathlib import Path

import pandas as pd

from .base import DatasetAdapter
from .common import label_text, manifest_frame, media_row, renamed_columns, safe_relative, text_or_none


class AudioIndexAdapter(DatasetAdapter):
    """Index native audio labels while preserving the original dataset name."""

    def build_manifest(self) -> pd.DataFrame:
        """Read paths, labels and optional capture metadata from the index."""
        folder = self.config.paths.data / "raw" / "audio_index"
        index = folder / "labels.csv"
        if not index.is_file():
            raise FileNotFoundError(f"Missing recording index {index}.")
        frame = renamed_columns(pd.read_csv(index, dtype=str))
        required = {"path", "label", "source_dataset"}
        if not required.issubset(frame):
            raise ValueError(f"{index} requires {', '.join(sorted(required))} columns")
        rows = []
        for record in frame.to_dict("records"):
            filename = text_or_none(record["path"])
            source = text_or_none(record["source_dataset"])
            if not filename or not source:
                raise ValueError(f"Missing audio path or source dataset in {index}")
            path = Path(filename)
            if not path.is_absolute():
                path = folder / safe_relative(filename)
            label = label_text(record["label"])
            rows.append(media_row(
                path, source, filename, "audio", label, "unlabeled" if label is None else "train",
                site_id=record.get("site_id"), timestamp=record.get("timestamp"),
                lat=record.get("lat"), lon=record.get("lon"), altitude_m=record.get("altitude_m"),
                habitat=record.get("habitat"), season=record.get("season"),
            ))
        return manifest_frame(rows)
