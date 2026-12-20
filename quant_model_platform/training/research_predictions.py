"""Persist walk-forward OOS predictions as a private research prediction set.

A completed training job already computes out-of-sample fold predictions for
the permutation test. This module materialises those rows into
``quant_ml.model_predictions`` and registers one active ``kind=research``
prediction set (``ps-research-<model_id>``) so portfolio research can consume
the model without re-running the folds.

Only fold test windows are written — never full-sample predictions — because
the latter would leak future labels into historical portfolio research.
New models default to ``visibility=private`` with the training job's user as
owner; legacy models without a visibility field are treated as public.
"""

from __future__ import annotations

import logging
import math
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from quant_model_platform.config import PlatformConfig
from quant_model_platform.db import (
    COLLECTION_MODELS,
    COLLECTION_PREDICTION_SETS,
    COLLECTION_PREDICTIONS,
)
from quant_model_platform.queue import clean_for_mongo
from quant_model_platform.timeutil import utcnow
from quant_model_platform.training.artifacts import load_oos_predictions

log = logging.getLogger(__name__)

RESEARCH_SOURCE = "training_walk_forward"
_BATCH_SIZE = 5000
_REQUIRED_COLUMNS = ("trade_date", "ts_code", "score")


def research_prediction_set_id(model_id: str) -> str:
    return f"ps-research-{model_id}"


def _find_model(models, model_id: str) -> Optional[Dict[str, Any]]:
    doc = models.find_one({"model_id": model_id})
    if doc is None:
        doc = models.find_one({"_id": model_id})
    return doc


def _normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in _REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"OOS predictions missing columns: {missing}")
    out = frame.copy()
    out["trade_date"] = (
        out["trade_date"]
        .astype(str)
        .str.replace("-", "", regex=False)
        .str.replace("/", "", regex=False)
        .str[:8]
    )
    out["ts_code"] = out["ts_code"].astype(str)
    out["score"] = pd.to_numeric(out["score"], errors="coerce")
    out = out.dropna(subset=["trade_date", "ts_code", "score"])
    out = out[out["score"].map(lambda value: math.isfinite(float(value)))]
    if "fold_id" in out.columns:
        out["fold_id"] = pd.to_numeric(out["fold_id"], errors="coerce")
    # Fold test windows are disjoint; keep one row per (date, symbol) defensively
    # so a caller with overlapping folds cannot create duplicate scores.
    out = out.drop_duplicates(subset=["trade_date", "ts_code"], keep="last")
    return out.reset_index(drop=True)


def _model_owner(model_doc: Dict[str, Any], job: Dict[str, Any]) -> str:
    owner = str(model_doc.get("owner_user_id") or "").strip()
    if owner:
        return owner
    owners = [str(value) for value in (model_doc.get("owner_user_ids") or []) if value]
    if owners:
        return owners[0]
    return str(job.get("user_id") or "").strip()


def _set_summary(set_doc: Dict[str, Any]) -> Dict[str, Any]:
    segments = list(set_doc.get("source_segments") or [])
    return {
        "prediction_set_id": set_doc.get("prediction_set_id"),
        "kind": set_doc.get("kind"),
        "status": set_doc.get("status"),
        "source": segments[0].get("source") if segments else set_doc.get("source"),
        "window": set_doc.get("window") or (segments[0].get("window") if segments else None),
        "first_trade_date": set_doc.get("first_trade_date"),
        "last_trade_date": set_doc.get("last_trade_date"),
        "date_count": int(set_doc.get("date_count") or 0),
        "prediction_count": int(set_doc.get("prediction_count") or 0),
        "source_segments": segments,
        "owner_user_id": set_doc.get("owner_user_id"),
        "visibility": set_doc.get("visibility"),
    }


def _update_model_prediction_sets(
    models,
    model_doc: Dict[str, Any],
    model_id: str,
    summary: Dict[str, Any],
) -> None:
    rows: List[Dict[str, Any]] = []
    found = False
    set_id = summary.get("prediction_set_id")
    for row in model_doc.get("prediction_sets") or []:
        if str((row or {}).get("prediction_set_id") or "") == set_id:
            rows.append({**(row or {}), **summary})
            found = True
        else:
            rows.append(row)
    if not found:
        rows.append(summary)
    query = {"_id": model_doc.get("_id") or model_id}
    models.update_one(query, {"$set": {"prediction_sets": rows, "updated_at": utcnow()}})


def _prediction_records(
    frame: pd.DataFrame,
    *,
    model_id: str,
    prediction_set_id: str,
    index_code: Optional[str],
    snapshot_id: Optional[str],
    source_job_id: str,
    result_id: str,
    window: str,
    now,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    has_fold = "fold_id" in frame.columns
    for row in frame.itertuples(index=False):
        record: Dict[str, Any] = {
            "prediction_id": str(uuid.uuid4()),
            "model_id": model_id,
            "prediction_set_id": prediction_set_id,
            "snapshot_id": snapshot_id,
            "source_job_id": source_job_id,
            "result_id": result_id,
            "index_code": index_code,
            "trade_date": str(row.trade_date),
            "ts_code": str(row.ts_code),
            "score": float(row.score),
            "research": True,
            "shadow": False,
            "source": RESEARCH_SOURCE,
            "window": window,
            "created_at": now,
        }
        if has_fold:
            fold_id = getattr(row, "fold_id", None)
            if fold_id is not None and fold_id == fold_id:
                record["fold_id"] = int(fold_id)
        records.append(record)
    return records


def _insert_batches(predictions, records: List[Dict[str, Any]]) -> None:
    for start in range(0, len(records), _BATCH_SIZE):
        predictions.insert_many(records[start : start + _BATCH_SIZE])


def persist_training_research_predictions(
    collections: Dict[str, Any],
    job: Dict[str, Any],
    result: Dict[str, Any],
    *,
    config: Optional[PlatformConfig] = None,
) -> Optional[Dict[str, Any]]:
    """Persist a training job's OOS rows and register its research set.

    Returns ``None`` when the job has no model_id or no OOS payload (synthetic
    smoke runs, legacy jobs). Raises on conflicting existing prediction sets so
    a rerun cannot silently overwrite another result's history; callers should
    log the failure without undoing the completed training job.
    """
    params = dict(job.get("params") or {})
    model_id = str(params.get("model_id") or "").strip()
    if not model_id:
        return None
    uri = str(result.get("oos_predictions_uri") or "").strip()
    if not uri:
        return None
    models = collections.get(COLLECTION_MODELS)
    predictions = collections.get(COLLECTION_PREDICTIONS)
    sets = collections.get(COLLECTION_PREDICTION_SETS)
    if models is None or predictions is None or sets is None:
        return None
    model_doc = _find_model(models, model_id)
    if model_doc is None:
        raise RuntimeError(
            f"model_id {model_id} is not registered; cannot persist research predictions"
        )
    job_id = str(job.get("job_id") or "").strip()
    result_id = str(result.get("result_id") or "").strip()
    if not job_id or not result_id:
        return None

    psid = research_prediction_set_id(model_id)
    existing = sets.find_one({"_id": psid}) or sets.find_one({"prediction_set_id": psid})
    if existing:
        existing_kind = str(existing.get("kind") or "")
        existing_job = str(existing.get("source_job_id") or "")
        existing_result = str(existing.get("result_id") or "")
        if existing_kind and existing_kind != "research":
            raise RuntimeError(
                f"prediction_set_id {psid} already exists with kind={existing_kind}"
            )
        if (existing_job and existing_job != job_id) or (
            existing_result and existing_result != result_id
        ):
            raise RuntimeError(
                f"prediction_set_id {psid} already belongs to job={existing_job or '?'} "
                f"result={existing_result or '?'}; refusing to overwrite"
            )

    cfg = config or PlatformConfig.from_env()
    cache_root = Path(cfg.parquet_root) / "cache"
    frame = _normalize_frame(load_oos_predictions(uri, cache_root=cache_root))
    if frame.empty:
        raise RuntimeError(f"OOS predictions for job {job_id} are empty")

    dates = sorted(frame["trade_date"].unique().tolist())
    first_trade_date = str(dates[0])
    last_trade_date = str(dates[-1])
    date_count = len(dates)
    prediction_count = int(len(frame))
    owner_user_id = _model_owner(model_doc, job)
    # New models are private. Legacy docs without visibility stay public so an
    # unmigrated environment keeps its existing research behaviour.
    visibility = str(model_doc.get("visibility") or "public").strip().lower()
    if visibility not in ("private", "public"):
        visibility = "public"
    index_code = str(
        params.get("index_code") or model_doc.get("index_code") or ""
    ).strip() or None
    snapshot_id = result.get("snapshot_id") or params.get("snapshot_id")
    train_days = params.get("train_days")
    window = f"rolling_{train_days}" if train_days is not None else "walk_forward"
    now = utcnow()
    segment = {
        "source": RESEARCH_SOURCE,
        "window": window,
        "first_trade_date": first_trade_date,
        "last_trade_date": last_trade_date,
        "date_count": date_count,
        "prediction_count": prediction_count,
    }
    set_doc = {
        "_id": psid,
        "prediction_set_id": psid,
        "model_id": model_id,
        "kind": "research",
        "status": "active",
        "model_state": str(model_doc.get("state") or "research"),
        "owner_user_id": owner_user_id or None,
        "owner_user_ids": [owner_user_id] if owner_user_id else [],
        "visibility": visibility,
        "window": window,
        "source": RESEARCH_SOURCE,
        "source_job_id": job_id,
        "result_id": result_id,
        "snapshot_id": snapshot_id,
        "first_trade_date": first_trade_date,
        "last_trade_date": last_trade_date,
        "date_count": date_count,
        "prediction_count": prediction_count,
        "source_segments": [segment],
        "schema_version": 1,
        "created_at": now,
        "updated_at": now,
    }
    records = _prediction_records(
        frame,
        model_id=model_id,
        prediction_set_id=psid,
        index_code=index_code,
        snapshot_id=snapshot_id,
        source_job_id=job_id,
        result_id=result_id,
        window=window,
        now=now,
    )
    # Idempotent retry: clear only this set's rows, then reinsert. The set
    # identity guard above prevents erasing another result's series.
    predictions.delete_many({"prediction_set_id": psid})
    _insert_batches(predictions, records)
    if existing:
        update_fields = {key: value for key, value in set_doc.items() if key != "_id"}
        sets.update_one({"_id": existing.get("_id") or psid}, {"$set": update_fields})
    else:
        sets.insert_one(clean_for_mongo(set_doc))
    _update_model_prediction_sets(models, model_doc, model_id, _set_summary(set_doc))
    log.info(
        "persisted research predictions model_id=%s set_id=%s rows=%s dates=%s visibility=%s",
        model_id,
        psid,
        prediction_count,
        date_count,
        visibility,
    )
    return {
        "prediction_set_id": psid,
        "model_id": model_id,
        "owner_user_id": owner_user_id or None,
        "visibility": visibility,
        "kind": "research",
        "status": "active",
        "first_trade_date": first_trade_date,
        "last_trade_date": last_trade_date,
        "date_count": date_count,
        "prediction_count": prediction_count,
        "window": window,
        "source": RESEARCH_SOURCE,
    }
