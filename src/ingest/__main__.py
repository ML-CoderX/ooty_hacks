"""Build a manifest from an adapter or a normalized sample inventory."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from src.io import ROOT, atomic_write, digest, key
from src.schema import MANIFEST, NOISE, ManifestRow, validate_manifest

LOG = logging.getLogger(__name__)


def read_inventory(path: Path) -> list[dict[str, Any]]:
    """Read the demo or an organizer-provided inventory CSV."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"id", "event_id", "modality", "path", "split", "source_dataset"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} must provide {sorted(required)}.")
        return list(reader)


def read_cct(path: Path, media_dir: Path) -> Iterable[dict[str, Any]]:
    """Adapt COCO Camera Traps annotations with a preassigned split per image."""
    with path.open(encoding="utf-8") as handle:
        document = json.load(handle)
    categories = {item["id"]: item["name"] for item in document["categories"]}
    labels: dict[str, set[str]] = {}
    for annotation in document["annotations"]:
        labels.setdefault(annotation["image_id"], set()).add(categories[annotation["category_id"]])
    for image in document["images"]:
        candidates = labels.get(image["id"], set())
        record_id = "cct-" + key(str(image["id"]))[:24]
        yield {
            "id": record_id, "event_id": image.get("seq_id") or record_id,
            "modality": "image", "path": str(media_dir / image["file_name"]),
            "label": next(iter(candidates)) if len(candidates) == 1 else None,
            "split": image.get("split", "unlabeled"), "site_id": image.get("location"),
            "timestamp": image.get("datetime"), "source_dataset": "nacti",
            "quality_flags": "multiple_reference_labels" if len(candidates) > 1 else "",
        }


def normalize_label(value: object, aliases: dict[str, str]) -> str | None:
    """Normalize casing, spacing and configured taxonomic synonyms."""
    label = " ".join(str(value or "").casefold().strip().split())
    if label in {"", "na", "n/a", "unknown", "unlabeled", "null"}:
        return None
    if label in {"noise", "empty", "background", "blank", NOISE}:
        return NOISE
    return aliases.get(label, label)


def _number(value: object, flag: str, flags: set[str], maximum: float | None = None) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(str(value))
        if math.isfinite(number) and (maximum is None or abs(number) <= maximum):
            return number
    except ValueError:
        pass
    flags.add(flag)
    return None


def build_manifest(
    records: Iterable[dict[str, Any]], output: Path, root: Path = ROOT,
    aliases: dict[str, str] | None = None,
) -> list[ManifestRow]:
    """Normalize records, drop genuine duplicates and reject cross-split reuse."""
    rows: list[ManifestRow] = []
    observed: dict[tuple[str, str], ManifestRow] = {}
    for raw in sorted(records, key=lambda item: (str(item.get("event_id")), str(item.get("id")))):
        required = ("id", "event_id", "modality", "path", "split", "source_dataset")
        missing = [name for name in required if raw.get(name) is None or not str(raw[name]).strip()]
        if missing:
            raise ValueError(f"Record {raw.get('id')!r} is missing required fields: {', '.join(missing)}.")
        flags = set(filter(None, str(raw.get("quality_flags") or "").split("|")))
        media_path = Path(raw["path"])
        source_path = root / media_path
        if not source_path.is_file():
            flags.add("missing_file")
            LOG.warning("Record %s is missing media at %s", raw["id"], source_path)
        synthetic = str(raw.get("synthetic_pairing") or "false").lower()
        if synthetic not in {"0", "1", "true", "false"}:
            raise ValueError(f"Invalid synthetic pairing flag for {raw['id']}.")
        timestamp = None
        if raw.get("timestamp"):
            try:
                timestamp = datetime.fromisoformat(str(raw["timestamp"]).replace("Z", "+00:00"))
                timestamp = timestamp.replace(tzinfo=timestamp.tzinfo or timezone.utc).astimezone(timezone.utc)
            except ValueError:
                flags.add("invalid_timestamp")
        row: ManifestRow = {
            "id": str(raw["id"]), "event_id": str(raw["event_id"]),
            "modality": str(raw["modality"]).strip().lower(),
            "path": media_path.as_posix(), "label": normalize_label(raw.get("label"), aliases or {}),
            "split": str(raw["split"]).strip().lower(), "site_id": str(raw.get("site_id") or "") or None,
            "timestamp": timestamp, "lat": _number(raw.get("lat"), "invalid_lat", flags, 90),
            "lon": _number(raw.get("lon"), "invalid_lon", flags, 180),
            "altitude_m": _number(raw.get("altitude_m"), "invalid_altitude", flags),
            "habitat": str(raw.get("habitat") or "").strip().casefold() or None,
            "season": str(raw.get("season") or "").strip().casefold() or None,
            "source_dataset": str(raw["source_dataset"]),
            "synthetic_pairing": synthetic in {"1", "true"}, "quality_flags": sorted(flags),
        }
        if source_path.is_file():
            identity = (row["modality"], digest(source_path))
            previous = observed.get(identity)
            if previous:
                if row["split"] != previous["split"]:
                    raise ValueError(f"Duplicate media crosses splits: {previous['id']} and {row['id']}.")
                if row["label"] != previous["label"]:
                    previous["label"] = None
                    previous["quality_flags"] = sorted(set(previous["quality_flags"]) | {"conflicting_labels"})
                LOG.info("Dropped duplicate %s of %s", row["id"], previous["id"])
                continue
            observed[identity] = row
        rows.append(row)
    validate_manifest(rows)
    table = pa.Table.from_pylist(rows, schema=MANIFEST)
    atomic_write(output, lambda path: pq.write_table(table, path))
    LOG.info("Wrote %s records to %s", len(rows), output)
    return rows


def main() -> None:
    """Run the chosen ingestion adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data" / "demo" / "inventory.csv")
    parser.add_argument("--adapter", choices=("inventory", "cct"), default="inventory")
    parser.add_argument("--media-dir", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.parquet")
    parser.add_argument("--aliases", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    records = read_inventory(args.source) if args.adapter == "inventory" else read_cct(args.source, args.media_dir)
    aliases = json.loads(args.aliases.read_text(encoding="utf-8")) if args.aliases else None
    build_manifest(records, args.manifest, aliases=aliases)


if __name__ == "__main__":
    main()
