"""BirdCLEF 2024 recordings and unlabeled Western Ghats soundscapes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .base import DatasetAdapter
from .common import AUDIO_SUFFIXES, label_text, manifest_frame, media_row, renamed_columns, safe_relative, text_or_none


def season_for_date(value: object) -> str | None:
    """Map a recording date to the demo's Western Ghats seasonal bins."""
    date = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(date):
        return None
    if 6 <= date.month <= 9:
        return "monsoon"
    if date.month in {10, 11}:
        return "post-monsoon"
    return "winter" if date.month in {12, 1, 2} else "pre-monsoon"


class BirdCLEFAdapter(DatasetAdapter):
    """Index the downloaded training subset and any unlabeled soundscapes."""

    def build_manifest(self) -> pd.DataFrame:
        """Preserve primary labels, date-derived season and reported coordinates."""
        base = self.config.paths.data / "raw" / "birdclef"
        metadata_path = base / "train_metadata.csv"
        if not metadata_path.is_file() and not (base / "train_audio").is_dir() and not (
            base / "unlabeled_soundscapes"
        ).is_dir():
            raise FileNotFoundError(f"BirdCLEF files are missing under {base}. Run scripts/download_data.py.")
        rows = []
        if metadata_path.is_file():
            frame = renamed_columns(pd.read_csv(metadata_path, dtype=str))
            if not {"path", "label"}.issubset(frame.columns):
                raise ValueError(f"{metadata_path} requires filename and primary_label columns")
            for record in frame.to_dict("records"):
                name = text_or_none(record["path"])
                if name is None:
                    raise ValueError(f"Missing filename in {metadata_path}")
                relative = safe_relative(name)
                path = base / relative if relative.parts[0] == "train_audio" else base / "train_audio" / relative
                if not path.is_file():
                    # The provider metadata may index the full competition instead of the downloaded subset.
                    continue
                date = record.get("timestamp")
                rows.append(media_row(
                    path, "birdclef-2024", path.relative_to(base).as_posix(), "audio",
                    record["label"], timestamp=date, lat=record.get("lat"), lon=record.get("lon"),
                    altitude_m=record.get("altitude_m"), habitat=record.get("habitat"),
                    site_id=record.get("site_id"), season=season_for_date(date),
                ))
        else:
            audio = base / "train_audio"
            for path in sorted(audio.glob("*/*")):
                if path.is_file() and path.suffix.casefold() in AUDIO_SUFFIXES:
                    rows.append(media_row(
                        path, "birdclef-local", path.relative_to(base).as_posix(), "audio",
                        label_text(path.parent.name),
                    ))
        index = base / "soundscapes.csv"
        if index.is_file():
            names = pd.read_csv(index, dtype=str)["filename"]
            soundscapes = [(base / "unlabeled_soundscapes" / safe_relative(name)) for name in names]
        else:
            soundscapes = sorted((base / "unlabeled_soundscapes").rglob("*"))
        for path in soundscapes:
            if path.is_file() and path.suffix.casefold() in AUDIO_SUFFIXES:
                rows.append(media_row(
                    path, "birdclef-2024", path.relative_to(base).as_posix(), "audio", None, "unlabeled",
                ))
        return manifest_frame(rows)
