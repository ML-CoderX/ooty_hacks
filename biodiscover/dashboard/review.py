"""Make explicit cluster review changes in a workspace-local output snapshot."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Any

from filelock import FileLock


def manifest_digest(root: Path) -> str:
    """Bind the live snapshot to the manifest that supplied its event IDs."""
    return hashlib.sha256((root / "data" / "manifest.parquet").read_bytes()).hexdigest()


def live_matches(root: Path) -> bool:
    """Report whether an existing live review copy belongs to the current manifest."""
    marker = root / "outputs_live" / ".manifest_sha256"
    if not marker.is_file():
        return False
    try:
        return marker.read_text(encoding="ascii").strip() == manifest_digest(root)
    except OSError:
        return False


def apply_review(root: Path, action: str, cluster_id: int, **values: Any) -> Any:
    """Invoke a review action with both its outputs and fitted models redirected."""
    from src import adapt
    from src.config import get_config

    submitted, live = root / "outputs", root / "outputs_live"
    cluster_path = submitted / "clusters.json"
    if not cluster_path.is_file():
        raise FileNotFoundError("Run python -m src.pipeline --stage cluster before reviewing candidates.")
    if json.loads(cluster_path.read_text(encoding="utf-8")).get("stub"):
        raise ValueError("Generate real predictions and clusters before reviewing candidates.")
    if action not in ("promote", "merge", "reject"):
        raise ValueError(f"Unknown review action {action!r}")
    config = get_config()
    with FileLock(str(live) + ".lock", timeout=10):
        if live.is_symlink() or (live / ".models").is_symlink():
            raise ValueError("The live review requires its own output and model directories.")
        if live.exists() and not live_matches(root):
            raise ValueError("The live review copy belongs to another manifest. Move it aside to start a new review.")
        if not live.exists():
            digest = manifest_digest(root)
            with TemporaryDirectory(prefix="dashboard-review-", dir=root) as temporary:
                snapshot = Path(temporary) / "snapshot"
                with FileLock(str(cluster_path) + ".lock", timeout=10):
                    shutil.copytree(submitted, snapshot, ignore=shutil.ignore_patterns("*.lock", ".models"))
                    if config.paths.models.is_dir():
                        shutil.copytree(config.paths.models, snapshot / ".models", ignore=shutil.ignore_patterns("*.lock"))
                if manifest_digest(root) != digest:
                    raise ValueError("The manifest changed during snapshot creation. Retry the review action.")
                (snapshot / ".manifest_sha256").write_text(digest, encoding="ascii")
                snapshot.replace(live)
        paths = config.paths.model_copy(update={
            "data": root / "data", "manifest_file": root / "data" / "manifest.parquet",
            "outputs": live, "model_directory": live / ".models",
        })
        review_config = config.model_copy(update={"paths": paths})
        if action == "promote":
            return adapt.promote_cluster(cluster_id, values["name"], values["reviewer"], config=review_config)
        if action == "merge":
            return adapt.merge_clusters(cluster_id, values["other"], config=review_config)
        return adapt.reject_cluster(cluster_id, values["reason"], config=review_config)
