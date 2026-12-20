"""Process one ``factor_incremental_jobs`` document."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from quant_model_platform.config import PlatformConfig
from quant_model_platform.db import (
    COLLECTION_FACTOR_INCREMENTAL_RESULTS,
    get_ml_collections,
)
from quant_model_platform.queue import HeartbeatTicker, JobQueue, clean_for_mongo
from quant_model_platform.timeutil import utcnow
from quant_model_platform.training.factor_incremental import run_factor_incremental_job

log = logging.getLogger(__name__)


def _artifact(result: Dict[str, Any]) -> Dict[str, Any]:
    meta = result.get("meta") or {}
    return {
        "index_code": result.get("index_code"),
        "feature_set": result.get("feature_set"),
        "baseline_features": result.get("baseline_features"),
        "candidate_features": result.get("candidate_features"),
        "folds": meta.get("folds"),
        "verdicts": result.get("verdicts") or [],
    }


def process_factor_incremental_job(
    job: Dict[str, Any],
    queue: JobQueue,
    *,
    config: Optional[PlatformConfig] = None,
    heartbeat_seconds: float = 30.0,
) -> Dict[str, Any]:
    job_id = str(job["job_id"])
    ticker = HeartbeatTicker(queue, job_id, heartbeat_seconds).start()
    try:
        cfg = config or PlatformConfig.from_env()
        result = run_factor_incremental_job(
            dict(job.get("params") or {}),
            job_id=job_id,
            config=cfg,
            heartbeat=lambda stage, message=None: queue.heartbeat(job_id, stage, message),
        )
        collections = get_ml_collections(config=cfg)
        result_doc = {**result, "created_at": utcnow()}
        collections[COLLECTION_FACTOR_INCREMENTAL_RESULTS].insert_one(
            clean_for_mongo(result_doc)
        )
        queue.complete(
            job_id,
            result_id=result["result_id"],
            artifact=_artifact(result),
        )
        return {
            "status": "completed",
            "job_id": job_id,
            "result_id": result["result_id"],
        }
    except Exception as exc:
        log.exception("factor incremental job failed job_id=%s", job_id)
        queue.fail(job_id, exc)
        return {"status": "failed", "job_id": job_id, "error_message": str(exc)}
    finally:
        ticker.stop()
