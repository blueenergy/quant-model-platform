"""Daily shadow predictions into quant_ml.model_predictions."""

from __future__ import annotations

import argparse
import logging
import os
import uuid

from quant_model_platform.config import PlatformConfig
from quant_model_platform.dataset.production import latest_price_date
from quant_model_platform.db import COLLECTION_SHADOW_JOBS, ensure_ml_indexes, get_ml_collections
from quant_model_platform.queue import JobQueue, WorkerLockHeld, clean_for_mongo, install_shutdown_handlers, run_worker_forever, worker_lock
from quant_model_platform.shadow.batch import WALK_FORWARD_TRAIN_MODES, run_shadow_batch
from quant_model_platform.shadow.health import refresh_model_health
from quant_model_platform.shadow.registry_sync import sync_shadow_profile_states
from quant_model_platform.shadow.resolve import load_enabled_shadow_profiles, resolve_profile_params
from quant_model_platform.timeutil import utcnow

log = logging.getLogger("model_shadow_loop")

SHADOW_RUN_KIND = "daily_shadow_batch"
_SHADOW_RUN_SUMMARY_KEYS = (
    "model_id",
    "index_code",
    "trade_date",
    "prediction_set_id",
    "snapshot_id",
    "source_job_id",
    "parquet_path",
    "n_predictions",
    "refit",
    "train_mode",
    "signal_date",
    "train_end",
    "n_train_rows",
    "n_train_dates",
    "feature_names",
)


def _execution_mode(params: dict) -> str:
    """Classify the run: daily walk-forward refit, full-sample refit, or inference."""
    train_mode = str(
        params.get("train_mode") or params.get("deploy_mode") or "full_sample"
    ).lower()
    if train_mode in WALK_FORWARD_TRAIN_MODES:
        return "walk_forward_refit"
    if params.get("use_saved_artifact") and params.get("artifact_uri"):
        return "artifact_inference"
    return "full_sample_refit"


def _shadow_jobs_collection(collections):
    if not isinstance(collections, dict):
        return None
    return collections.get(COLLECTION_SHADOW_JOBS)


def _start_shadow_run(collections, *, profile, params, trigger, worker_id):
    """Insert a ``running`` record so the factory page can show in-flight refits."""
    coll = _shadow_jobs_collection(collections)
    if coll is None:
        return None
    job_id = str(uuid.uuid4())
    now = utcnow()
    profile_id = profile.get("profile_id") or params.get("profile_id")
    doc = {
        "job_id": job_id,
        "kind": SHADOW_RUN_KIND,
        "status": "running",
        "profile_id": profile_id,
        "model_id": params.get("model_id"),
        "index_code": params.get("index_code"),
        "execution_mode": _execution_mode(params),
        "train_mode": str(
            params.get("train_mode") or params.get("deploy_mode") or "full_sample"
        ).lower(),
        "trigger": trigger,
        "worker_id": worker_id,
        "created_at": now,
        "started_at": now,
        "updated_at": now,
        "attempts": 1,
    }
    try:
        coll.insert_one(doc)
    except Exception:
        # Observability must never break the prediction write.
        log.warning("shadow run record insert failed", exc_info=True)
        return None
    return job_id


def _finish_shadow_run(collections, job_id, *, status, summary=None, error=None):
    if not job_id:
        return
    coll = _shadow_jobs_collection(collections)
    if coll is None:
        return
    now = utcnow()
    fields = {"status": status, "completed_at": now, "updated_at": now}
    if summary:
        fields.update(
            {
                key: clean_for_mongo(summary.get(key))
                for key in _SHADOW_RUN_SUMMARY_KEYS
                if key in summary
            }
        )
    if error is not None:
        fields["error_message"] = str(error)
    try:
        coll.update_one({"job_id": job_id}, {"$set": fields})
    except Exception:
        log.warning("shadow run record update failed", exc_info=True)


def _profile_labels(profile: dict) -> set:
    """Names a CLI ``--profile-id`` may match: profile/model id or source job."""
    labels = set()
    for key in ("profile_id", "model_id"):
        value = profile.get(key)
        if value:
            labels.add(str(value))
    params = profile.get("params") or {}
    for key in ("model_id", "profile_id", "source_job_id"):
        value = params.get(key)
        if value:
            labels.add(str(value))
    return labels


def run_all_configured_shadow_batches(
    config: PlatformConfig,
    profile_ids=None,
    *,
    trigger: str = "shadow_loop",
    worker_id: str | None = None,
) -> list:
    collections = get_ml_collections(config=config)
    try:
        sync_shadow_profile_states(collections)
    except Exception:
        # Profile sync must not block today's predictions; the next run retries.
        log.exception("shadow registry sync failed")
    profiles = load_enabled_shadow_profiles(collections)
    if not profiles:
        raise RuntimeError(
            "no shadow profiles configured; set MODEL_SHADOW_PROFILES JSON or model_shadow_profiles in Mongo"
        )
    requested = {str(value) for value in (profile_ids or []) if str(value).strip()}
    if requested:
        profiles = [p for p in profiles if requested & _profile_labels(p)]
        if not profiles:
            raise RuntimeError(
                f"no enabled shadow profile matches {sorted(requested)}"
            )
    summaries = []
    failures = []
    for profile in profiles:
        params = resolve_profile_params(profile, collections)
        name = profile.get("profile_id") or params.get("model_id") or params.get("source_job_id")
        log.info("shadow profile start: %s", name)
        run_id = _start_shadow_run(
            collections,
            profile=profile,
            params=params,
            trigger=trigger,
            worker_id=worker_id,
        )
        try:
            summary = run_shadow_batch(params, config, collections=collections)
        except Exception as exc:  # one broken profile must not block the others
            log.exception("shadow profile failed: %s", name)
            _finish_shadow_run(collections, run_id, status="failed", error=exc)
            failures.append({"profile": name, "error": str(exc)})
            continue
        _finish_shadow_run(collections, run_id, status="completed", summary=summary)
        summaries.append(summary)
        log.info("shadow profile done: %s -> %s", name, summary)
    try:
        latest_market_date = latest_price_date(
            collections["db"].client,
            data_db_name=config.data_db_name,
        )
        health = refresh_model_health(
            collections,
            latest_market_date=latest_market_date,
        )
        log.info("model registry health refreshed: %s", health)
    except Exception:
        # Health refresh is observational; never let it fail the prediction run.
        log.exception("model registry health refresh failed")
    if failures:
        # Still raise so the run is not green, but only after every healthy
        # profile (notably the live csi1000 one) has written its rows.
        raise RuntimeError(f"{len(failures)} shadow profile(s) failed: {failures}")
    return summaries


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Shadow prediction loop")
    parser.add_argument("--worker-id", default=os.getenv("MODEL_SHADOW_WORKER_ID", "shadow-1"))
    parser.add_argument("--interval-seconds", type=float, default=float(os.getenv("MODEL_SHADOW_LOOP_INTERVAL_SECONDS", "300")))
    parser.add_argument("--lock-file", default=os.getenv("MODEL_SHADOW_LOCK_FILE", "/tmp/model_shadow_worker.lock"))
    parser.add_argument("--once", action="store_true", help="Run configured shadow profiles once and exit")
    parser.add_argument(
        "--profile-id",
        action="append",
        default=[],
        help="Run only profiles matching this id/model_id/source_job_id (repeatable)",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Dev only: run one synthetic csi1000 batch (ignores MODEL_SHADOW_PROFILES)",
    )
    args = parser.parse_args(argv)
    install_shutdown_handlers()
    cfg = PlatformConfig.from_env()
    collections = get_ml_collections(config=cfg)
    ensure_ml_indexes(collections)
    queue = JobQueue(jobs=collections[COLLECTION_SHADOW_JOBS], worker_type="model_shadow")

    def step() -> None:
        job = queue.claim(args.worker_id)
        if not job:
            try:
                run_all_configured_shadow_batches(
                    cfg,
                    profile_ids=args.profile_id,
                    trigger="daemon",
                    worker_id=args.worker_id,
                )
            except Exception:
                # A stale/retrain-needed profile must not take the continuous
                # worker down after max_consecutive_failures. --once still
                # exits non-zero so the cron log carries the failure.
                log.exception("configured shadow batch had failures; worker continues")
            return
        try:
            queue.heartbeat(job["job_id"], "shadow", "predict")
            summary = run_shadow_batch(dict(job.get("params") or {}), cfg, collections=collections)
            queue.complete(job["job_id"], **summary)
        except Exception as exc:
            queue.fail(job["job_id"], exc)
            raise

    if args.synthetic:
        summary = run_shadow_batch({"index_code": "csi1000", "model_kind": "ridge", "mode": "synthetic"}, cfg)
        log.info("shadow synthetic once: %s", summary)
        return 0

    if args.once:
        summaries = run_all_configured_shadow_batches(
            cfg,
            profile_ids=args.profile_id,
            trigger="cron_once",
            worker_id=args.worker_id,
        )
        log.info("shadow once complete: %s", summaries)
        return 0

    try:
        with worker_lock(args.lock_file, label="model-shadow"):
            return run_worker_forever(step, interval_seconds=args.interval_seconds, max_consecutive_failures=5, logger=log)
    except WorkerLockHeld as exc:
        log.warning("%s", exc)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
