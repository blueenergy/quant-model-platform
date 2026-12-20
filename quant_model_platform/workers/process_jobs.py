"""Process one model_training_jobs document."""

from __future__ import annotations

import logging
import uuid
from quant_model_platform.timeutil import utcnow
from pathlib import Path
from typing import Any, Dict, Optional

from quant_model_platform.config import PlatformConfig
from quant_model_platform.db import COLLECTION_JOBS, COLLECTION_RESULTS, get_ml_collections
from quant_model_platform.queue import HeartbeatTicker, JobQueue, clean_for_mongo
from quant_model_platform.training.pipeline import run_training_job
from quant_model_platform.training.registry import register_trained_model
from quant_model_platform.training.research_predictions import (
    persist_training_research_predictions,
)

log = logging.getLogger(__name__)


def process_model_training_job(
    job: Dict[str, Any],
    queue: JobQueue,
    *,
    config: Optional[PlatformConfig] = None,
    heartbeat_seconds: float = 30.0,
) -> Dict[str, Any]:
    job_id = str(job["job_id"])
    ticker = HeartbeatTicker(queue, job_id, heartbeat_seconds).start()
    try:
        queue.heartbeat(job_id, "training", "running pipeline")
        cfg = config or PlatformConfig.from_env()
        result = run_training_job(
            dict(job.get("params") or {}),
            parquet_root=Path(cfg.parquet_root),
            config=cfg,
        )
        collections = get_ml_collections(config=cfg)
        result_doc = {
            **result,
            "job_id": job_id,
            "created_at": utcnow(),
        }
        collections[COLLECTION_RESULTS].insert_one(clean_for_mongo(result_doc))
        queue.complete(job_id, result_id=result["result_id"])
        try:
            register_trained_model(collections, job, result_doc)
        except Exception:
            # A registry write failure must not undo a completed training job.
            log.exception("model registry registration failed job_id=%s", job_id)
        try:
            pred_set = persist_training_research_predictions(
                collections,
                job,
                result_doc,
                config=cfg,
            )
            if pred_set:
                log.info(
                    "registered research prediction set job_id=%s set_id=%s",
                    job_id,
                    pred_set.get("prediction_set_id"),
                )
        except Exception:
            # Research score persistence is derived from the completed job and
            # can be retried from the staged OOS Parquet; never fail the job.
            log.exception("research prediction persistence failed job_id=%s", job_id)
        return {"status": "completed", "job_id": job_id, "result_id": result["result_id"]}
    except Exception as exc:
        log.exception("model training job failed job_id=%s", job_id)
        queue.fail(job_id, exc)
        return {"status": "failed", "job_id": job_id, "error_message": str(exc)}
    finally:
        ticker.stop()


def enqueue_synthetic_job(collections: Dict[str, Any], *, user_id: str = "system", model_kind: str = "ridge") -> str:
    job_id = str(uuid.uuid4())
    doc = {
        "job_id": job_id,
        "user_id": user_id,
        "name": "synthetic-mvp",
        "status": "pending",
        "created_at": utcnow(),
        "params": {"index_code": "csi1000", "model_kind": model_kind},
    }
    collections[COLLECTION_JOBS].insert_one(doc)
    return job_id
