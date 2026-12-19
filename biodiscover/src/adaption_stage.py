"""Budgeted Adaption Adaptive Data jobs with resumable provenance and offline replay."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import tarfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from filelock import FileLock

from .config import ROOT, ProjectConfig, get_config
from .logging_utils import configure_logging, get_logger
from .schema import atomic_write, save_json

LOG = get_logger(__name__)
BASE_URL = "https://api.prod.adaptionlabs.ai"
RECIPE = {"prompt_rephrase": False, "deduplication": False, "reasoning_traces": False}
COLUMN_MAPPING = {"prompt": "prompt", "completion": "completion"}


class StageError(RuntimeError):
    """An Adaption-specific error safe to include in local logs."""


@dataclass(frozen=True)
class Job:
    """State persisted independently of the active network connection."""

    fingerprint: str
    rows_digest: str
    name: str
    input_rows: int
    stage: str
    status: str = "pending"
    source_dataset_id: str | None = None
    dataset_id: str | None = None
    run_id: str | None = None
    estimate: dict[str, float | None] | None = None
    credits_used: float | None = None
    quality_before: float | None = None
    quality_after: float | None = None
    output_rows: int | None = None


@dataclass(frozen=True)
class Result:
    """Live, cached, or skipped outcome without fabricated output."""

    mode: str
    status: str
    job: Job | None = None
    path: Path | None = None


def _value(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _numeric(obj: Any, name: str) -> float | None:
    value = _value(obj, name)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def _hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _error(exc: Exception) -> str:
    """Keep provider payloads, signed URLs and credentials out of logs."""
    if isinstance(exc, StageError):
        return str(exc)
    code = getattr(exc, "status_code", None)
    return f"{type(exc).__name__} ({code})" if isinstance(code, int) else type(exc).__name__


def _key() -> str | None:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    return os.environ.get("ADAPTION_API_KEY", "").strip() or None


class AdaptionStage:
    """Use the official Adaptive Data SDK behind one logged, budgeted interface."""

    def __init__(self, config: ProjectConfig, *, client: Any = None, stage: str = "U1") -> None:
        """Accept an injected SDK client for isolated tests."""
        self.config = config
        self.stage = stage
        self.client = client
        self.owned_client = False
        self.cache = config.paths.data / "adaption" / "cache"
        self.work = config.paths.cache / "adaption"
        self.log = config.paths.outputs / "adaption_log.json"

    def close(self) -> None:
        """Release the SDK client constructed by this wrapper."""
        if self.owned_client and self.client is not None:
            self.client.close()
            self.client = None

    def _client(self) -> Any:
        if self.client is None:
            key = _key()
            if not key:
                raise StageError("missing_api_key")
            from adaption import Adaption

            self.client = Adaption(api_key=key, base_url=BASE_URL, max_retries=0, timeout=25)
            self.owned_client = True
        return self.client

    def _record(
        self, action: str, mode: str, status: str, job: Job | None = None,
        *, started: str | None = None, **extra: Any,
    ) -> None:
        now = _now()
        entry = {
            "stage": self.stage, "action": action, "mode": mode, "status": status,
            **{key: getattr(job, key, None) for key in (
                "dataset_id", "source_dataset_id", "run_id", "input_rows", "output_rows", "estimate",
                "credits_used", "quality_before", "quality_after", "fingerprint",
            )},
            "started_at": started or now, "finished_at": now, **extra,
        }
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.log) + ".lock", timeout=10):
            entries = json.loads(self.log.read_text(encoding="utf-8")) if self.log.is_file() else []
            entries.append(entry)
            text = json.dumps(entries, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            atomic_write(self.log, lambda path: path.write_text(text, encoding="utf-8"))

    def skip(self, reason: str) -> Result:
        """Record a deliberate offline or fixture skip."""
        self._record("execute", "skipped", reason)
        return Result("skipped", reason)

    def record_profile(self, result: Result, cluster_id: int, profile: dict[str, Any], *, attached: bool) -> None:
        """Record a returned U3 profile and its attachment status for review."""
        self._record("profile", result.mode, "attached" if attached else "profile_ready", result.job,
                     cluster_id=cluster_id, profile=profile)

    def _call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        for attempt in range(3):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                retryable = status in (408, 429) or (isinstance(status, int) and status >= 500)
                retryable |= type(exc).__name__ in {
                    "APIConnectionError", "APITimeoutError", "TimeoutError", "ConnectError", "ReadTimeout",
                }
                if not retryable or attempt == 2:
                    raise
                sleep(2 ** attempt)
        raise AssertionError("unreachable retry")

    def check_access(self) -> dict[str, Any]:
        """Check authentication with one dataset list request when a key is available."""
        start = _now()
        try:
            sdk_version = version("adaption")
        except PackageNotFoundError:
            sdk_version = None
        present = bool(_key())
        report = {"sdk_version": sdk_version, "base_url": BASE_URL, "key_present": present,
                  "client_constructed": False, "list_status": "not_attempted", "credit_balance": None}
        if not present and self.client is None:
            self._record("doctor", "skipped", "missing_api_key", started=start)
            return report
        try:
            client = self._client()
            report["client_constructed"] = True
            page = self._call(client.datasets.list, limit=1)
            report["list_status"] = "ok"
            report["credit_balance"] = _numeric(page, "available_credits")
            self._record("doctor", "live", "ok", started=start)
        except Exception as exc:
            report["list_status"] = _error(exc)
            self._record("doctor", "live", "api_error", started=start, reason=_error(exc))
        return report

    def _inputs(self, df: pd.DataFrame, mapping: dict, controls: dict, recipe: dict, name: str) -> tuple[Job, bytes]:
        if df.empty or len(df) > self.config.adaption.pilot_rows:
            raise StageError("invalid_or_over_limit_pilot_rows")
        if not df.columns.is_unique or mapping.get("prompt") not in df:
            raise StageError("required_prompt_column_missing")
        if not df[mapping["prompt"]].fillna("").map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise StageError("blank_prompt")
        body = df.reindex(sorted(df.columns), axis=1).to_csv(index=False, lineterminator="\n").encode("utf-8")
        rows_digest = _hash(body)
        fingerprint = _hash(_canonical([1, rows_digest, mapping, controls, recipe]))
        return Job(fingerprint, rows_digest, name, len(df), self.stage), body

    def _state(self, job: Job) -> Path:
        return self.work / f"{job.fingerprint}.json"

    def _save_job(self, job: Job) -> None:
        save_json(self._state(job), asdict(job))

    def _read_cache(self, job: Job, *, compatible: bool = False) -> Result | None:
        if not self.config.adaption.use_cached_fallback:
            return None
        exact = self.cache / f"{job.fingerprint}.json"
        receipts = [exact]
        if compatible:
            receipts += [path for path in sorted(self.cache.glob("*.json")) if path != exact]
        for path in receipts:
            try:
                meta = json.loads(path.read_text(encoding="utf-8"))
                saved = Job(**meta["job"])
                artifact = path.with_suffix(".parquet")
                if (meta["provider"] != "adaption" or saved.status != "succeeded" or
                        not saved.dataset_id or not saved.run_id or saved.fingerprint != path.stem or
                        saved.rows_digest != job.rows_digest or
                        (path != exact and (saved.name != job.name or saved.stage != job.stage)) or
                        _hash(artifact.read_bytes()) != meta["output_sha256"]):
                    continue
                return Result("cached", "reused", saved, artifact)
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return None

    def _poll(self, dataset_id: str, timeout: float, poll_seconds: float, *, ingest: bool = False) -> Any:
        deadline = monotonic() + timeout
        delay = poll_seconds
        datasets = self._client().datasets
        while True:
            status = self._call(datasets.get_status, dataset_id)
            state = _value(status, "status")
            if state == "succeeded" or (ingest and state == "awaiting_input" and _value(status, "row_count")):
                return status
            if state in {"failed", "preprocessing_failed", "cancelled"}:
                raise StageError("provider_dataset_failed")
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise StageError("provider_wait_timeout")
            sleep(min(delay, remaining))
            delay = min(30, 1.5 * delay)

    def submit(
        self, df: pd.DataFrame, column_mapping: dict, controls: dict, recipe: dict, name: str,
        estimate_only: bool = False,
    ) -> Result:
        """Upload and estimate the exact request, then launch at most once if within budget."""
        job, body = self._inputs(df, column_mapping, controls, recipe, name)
        self.work.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self._state(job)) + ".lock", timeout=10):
            return self._submit(job, body, column_mapping, controls, recipe, estimate_only)

    def _submit(self, job: Job, body: bytes, mapping: dict, controls: dict, recipe: dict, estimate_only: bool) -> Result:
        started = _now()
        hit = self._read_cache(job)
        if hit:
            self._record("submit", "cached", "reused", hit.job, started=started, credits_used=0)
            return hit
        state = self._state(job)
        if state.is_file():
            job = Job(**json.loads(state.read_text(encoding="utf-8")))
        artifact = self.cache / f"{job.fingerprint}.parquet"
        if job.status == "succeeded" and job.run_id and artifact.is_file() and not self.config.adaption.use_cached_fallback:
            self._record("submit", "skipped", "already_completed_cache_disabled", job, started=started)
            return Result("skipped", "already_completed_cache_disabled", job)
        if job.run_id and not estimate_only:
            self._record("submit", "live", "resumed_existing_run", job, started=started)
            return Result("live", "resumed", job)
        try:
            datasets = self._client().datasets
            if not job.source_dataset_id:
                with TemporaryDirectory(dir=self.work) as directory:
                    file = Path(directory) / "seed.csv"
                    file.write_bytes(body)
                    # Upload retries are deliberately file-granular; adaptation uses a documented idempotency key.
                    upload = datasets.upload_file(file, name=f"biodiscover-{job.fingerprint[:12]}")
                source_id = _value(upload, "dataset_id")
                if not source_id:
                    raise StageError("provider_missing_source_dataset_id")
                job = replace(job, source_dataset_id=source_id)
                self._save_job(job)
                self._record("upload", "live", "uploaded", job, started=started)
            self._poll(job.source_dataset_id, self.config.adaption.timeout_seconds,
                       self.config.adaption.poll_seconds, ingest=True)
            request = {
                "column_mapping": mapping, "brand_controls": controls,
                "recipe_specification": {"recipes": recipe},
                "job_specification": {"max_rows": job.input_rows, "idempotency_key": job.fingerprint},
            }
            quote = self._call(datasets.adapt, job.source_dataset_id, estimate=True, **request)
            credits = _numeric(quote, "estimated_credits_consumed")
            job = replace(job, estimate={"credits": credits, "minutes": _numeric(quote, "estimated_minutes")})
            self._save_job(job)
            LOG.info("Adaption estimate %s credits, %s minutes, %s rows", credits, job.estimate["minutes"], job.input_rows)
            self._record("estimate", "live", "estimated", job, started=started)
            if credits is None or credits < 0 or _value(quote, "estimate") is not True or _value(quote, "run_id"):
                raise StageError("provider_invalid_estimate")
            if credits > self.config.adaption.max_credits:
                raise StageError("estimate_over_budget")
            if estimate_only:
                return Result("live", "estimated", job)
            run = self._call(datasets.adapt, job.source_dataset_id, estimate=False, **request)
            run_id, dataset_id = _value(run, "run_id"), _value(run, "dataset_id")
            if not run_id or not dataset_id:
                raise StageError("provider_missing_run_identifiers")
            job = replace(job, run_id=run_id, dataset_id=dataset_id, status="submitted",
                          credits_used=_numeric(run, "credits_used"))
            self._save_job(job)
            self._record("submit", "live", "submitted", job, started=started)
            return Result("live", "submitted", job)
        except Exception as exc:
            return self._fallback(job, "submit", exc, started)

    def _fallback(self, job: Job, action: str, error: Exception, started: str) -> Result:
        reason = _error(error)
        hit = self._read_cache(job, compatible=True)
        missing_key = reason == "missing_api_key"
        if not missing_key:
            self._record(action, "live", "failed", job, started=started, reason=reason)
        status = "fallback" if hit else reason
        self._record(action, "cached" if hit else "skipped", status, hit.job if hit else job,
                     started=started, reason=reason, **({"credits_used": 0} if hit else {}))
        LOG.warning("Adaption %s %s (%s)", self.stage, "reused a cached artifact" if hit else "unavailable", reason)
        return hit or Result("skipped", reason, job)

    def _job_by_id(self, identifier: str) -> Job | None:
        for path in self.work.glob("*.json"):
            fields = json.loads(path.read_text(encoding="utf-8"))
            if identifier in {fields.get("run_id"), fields.get("dataset_id")}:
                return Job(**fields)
        return None

    def wait(self, run_id: str, timeout: float, poll_seconds: float) -> Any:
        """Poll the output dataset associated with a recorded run ID."""
        started = _now()
        job = self._job_by_id(run_id)
        if job is None or job.dataset_id is None:
            raise StageError("unknown_run_id")
        try:
            status = self._poll(job.dataset_id, timeout, poll_seconds)
        except Exception as exc:
            self._record("wait", "live", "failed", job, started=started, reason=_error(exc))
            raise
        self._record("wait", "live", "succeeded", job, started=started)
        return status

    def evaluate(self, dataset_id: str) -> dict[str, Any]:
        """Read provider quality, allowing a completed job whose evaluation is still pending."""
        started = _now()
        job = self._job_by_id(dataset_id)
        datasets = self._client().datasets
        deadline = monotonic() + min(45, self.config.adaption.timeout_seconds)
        try:
            while True:
                response = self._call(datasets.get_evaluation, dataset_id)
                status = _value(response, "status")
                quality = _value(response, "quality")
                remaining = deadline - monotonic()
                if quality is not None or status in {"failed", "skipped", "succeeded"} or remaining <= 0:
                    break
                sleep(min(self.config.adaption.poll_seconds, remaining))
            before, after = _numeric(quality, "score_before"), _numeric(quality, "score_after")
            if job is not None:
                job = replace(job, quality_before=before, quality_after=after)
                self._save_job(job)
            self._record("evaluate", "live", status or "pending", job, started=started, dataset_id=dataset_id)
            return {"status": status, "quality_before": before, "quality_after": after}
        except Exception as exc:
            self._record("evaluate", "live", "failed", job, started=started, dataset_id=dataset_id, reason=_error(exc))
            return {"status": "unavailable", "quality_before": None, "quality_after": None}

    def download(self, dataset_id: str, out_path: Path) -> int:
        """Download official Parquet shards and write a single validated Parquet artifact."""
        started = _now()
        job = self._job_by_id(dataset_id)
        try:
            datasets = self._client().datasets
            # Retry the entire read when the connection drops partway through an export.
            payload = self._call(lambda: datasets.download(dataset_id, file_format="parquet").read())
            with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as bundle:
                members = [member for member in bundle.getmembers() if member.isfile() and member.name.endswith(".parquet")]
                if not members or sum(member.size for member in members) > 32 * 1024**2:
                    raise StageError("provider_invalid_parquet_archive")
                shards = []
                for member in members:
                    with bundle.extractfile(member) as source:
                        shards.append(pq.read_table(io.BytesIO(source.read())).to_pandas())
            frame = pd.concat(shards, ignore_index=True)
            if frame.empty:
                raise StageError("provider_empty_export")
            atomic_write(out_path, lambda temporary: frame.to_parquet(temporary, index=False))
            if job is not None:
                job = replace(job, output_rows=len(frame))
                self._save_job(job)
            self._record("download", "live", "downloaded", job, started=started, dataset_id=dataset_id,
                         output_rows=len(frame))
            return len(frame)
        except Exception as exc:
            self._record("download", "live", "failed", job, started=started, dataset_id=dataset_id, reason=_error(exc))
            raise

    def execute(
        self, df: pd.DataFrame, column_mapping: dict, controls: dict, recipe: dict, name: str,
        *, estimate_only: bool = False, disabled: bool = False,
    ) -> Result:
        """Run the stage safely and persist verified download provenance for offline replay."""
        if disabled or not self.config.adaption.enabled:
            return self.skip("disabled")
        job, body = self._inputs(df, column_mapping, controls, recipe, name)
        started = _now()
        self.work.mkdir(parents=True, exist_ok=True)
        try:
            with FileLock(str(self._state(job)) + ".lock", timeout=1):
                result = self._submit(job, body, column_mapping, controls, recipe, estimate_only)
                if result.mode != "live" or estimate_only:
                    return result
                job = result.job
                if job is None or job.run_id is None or job.dataset_id is None:
                    raise StageError("provider_missing_run_identifiers")
                self.wait(job.run_id, self.config.adaption.timeout_seconds, self.config.adaption.poll_seconds)
                quality = self.evaluate(job.dataset_id)
                LOG.info("Adaption evaluation %s", quality)
                artifact = self.cache / f"{job.fingerprint}.parquet"
                self.download(job.dataset_id, artifact)
                job = replace(self._job_by_id(job.run_id) or job, status="succeeded")
                save_json(artifact.with_suffix(".json"), {
                    "provider": "adaption", "job": asdict(job), "output_sha256": _hash(artifact.read_bytes()),
                })
                self._save_job(job)
                self._record("execute", "live", "succeeded", job, started=started)
                return Result("live", "succeeded", job, artifact)
        except Exception as exc:
            return self._fallback(job, "execute", exc, started)


def main() -> None:
    """Run the sponsor doctor, estimate-only check, or species knowledge pilot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doctor", action="store_true")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--no-adaption", action="store_true")
    args = parser.parse_args()
    configure_logging()
    config = get_config()
    if args.doctor:
        stage = AdaptionStage(config, stage="doctor")
        try:
            LOG.info("Adaption doctor %s", json.dumps(stage.check_access(), sort_keys=True))
        finally:
            stage.close()
    else:
        from .adaption_knowledge import run_species_knowledge

        result = run_species_knowledge(config, disabled=args.no_adaption, estimate_only=args.estimate_only)
        LOG.info("Adaption U1 %s (%s)", result.mode, result.status)


if __name__ == "__main__":
    main()
