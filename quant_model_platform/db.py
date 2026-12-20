"""quant_ml Mongo collections (never writes production score/trading DBs)."""

from __future__ import annotations

from typing import Any, Dict

from pymongo import ASCENDING, DESCENDING, MongoClient

from quant_model_platform.config import PlatformConfig

COLLECTION_JOBS = "model_training_jobs"
COLLECTION_RESULTS = "model_training_results"
COLLECTION_DATASETS = "dataset_manifests"
COLLECTION_PREDICTIONS = "model_predictions"
COLLECTION_PREDICTION_SETS = "prediction_sets"
COLLECTION_SHADOW_JOBS = "model_shadow_jobs"
COLLECTION_SHADOW_PROFILES = "model_shadow_profiles"
COLLECTION_MODELS = "models"
COLLECTION_WORKER_STATUS = "model_training_worker_status"
COLLECTION_FACTOR_INCREMENTAL_JOBS = "factor_incremental_jobs"
COLLECTION_FACTOR_INCREMENTAL_RESULTS = "factor_incremental_results"

_CHANNEL_INDEX = "index_code_1_channel_1"


def get_ml_client(config: PlatformConfig | None = None) -> MongoClient:
    cfg = config or PlatformConfig.from_env()
    # tz_aware: BSON dates carry no timezone and decode naive by default, which
    # reads as local wall-clock time. Hand back aware UTC instead — see timeutil.
    return MongoClient(cfg.mongo_uri, tz_aware=True)


def get_ml_collections(client: MongoClient | None = None, config: PlatformConfig | None = None) -> Dict[str, Any]:
    cfg = config or PlatformConfig.from_env()
    db = (client or get_ml_client(cfg))[cfg.quant_ml_db]
    return {
        "db": db,
        COLLECTION_JOBS: db[COLLECTION_JOBS],
        COLLECTION_RESULTS: db[COLLECTION_RESULTS],
        COLLECTION_DATASETS: db[COLLECTION_DATASETS],
        COLLECTION_PREDICTIONS: db[COLLECTION_PREDICTIONS],
        COLLECTION_PREDICTION_SETS: db[COLLECTION_PREDICTION_SETS],
        COLLECTION_SHADOW_JOBS: db[COLLECTION_SHADOW_JOBS],
        COLLECTION_SHADOW_PROFILES: db[COLLECTION_SHADOW_PROFILES],
        COLLECTION_MODELS: db[COLLECTION_MODELS],
        COLLECTION_WORKER_STATUS: db[COLLECTION_WORKER_STATUS],
        COLLECTION_FACTOR_INCREMENTAL_JOBS: db[COLLECTION_FACTOR_INCREMENTAL_JOBS],
        COLLECTION_FACTOR_INCREMENTAL_RESULTS: db[COLLECTION_FACTOR_INCREMENTAL_RESULTS],
    }


def ensure_ml_indexes(collections: Dict[str, Any]) -> None:
    jobs = collections[COLLECTION_JOBS]
    jobs.create_index([("job_id", ASCENDING)], unique=True)
    jobs.create_index([("status", ASCENDING), ("created_at", ASCENDING)])
    results = collections[COLLECTION_RESULTS]
    results.create_index([("result_id", ASCENDING)], unique=True)
    results.create_index([("job_id", ASCENDING)])
    datasets = collections[COLLECTION_DATASETS]
    datasets.create_index([("snapshot_id", ASCENDING)], unique=True)
    # Only channel-tagged manifests are unique per index; uuid training snapshots repeat.
    legacy = datasets.index_information().get(_CHANNEL_INDEX)
    if legacy is not None and "partialFilterExpression" not in legacy:
        datasets.drop_index(_CHANNEL_INDEX)
    datasets.create_index(
        [("index_code", ASCENDING), ("channel", ASCENDING)],
        name=_CHANNEL_INDEX,
        unique=True,
        partialFilterExpression={"channel": {"$exists": True}},
    )
    datasets.create_index([("content_hash", ASCENDING)])
    preds = collections[COLLECTION_PREDICTIONS]
    preds.create_index([("model_id", ASCENDING), ("trade_date", ASCENDING), ("ts_code", ASCENDING)])
    preds.create_index([("prediction_set_id", ASCENDING), ("trade_date", ASCENDING)])
    preds.create_index([("trade_date", ASCENDING)])
    prediction_sets = collections.get(COLLECTION_PREDICTION_SETS)
    if prediction_sets is not None:
        prediction_sets.create_index([("prediction_set_id", ASCENDING)], unique=True)
        prediction_sets.create_index([("model_id", ASCENDING), ("kind", ASCENDING), ("status", ASCENDING)])
        prediction_sets.create_index([("owner_user_id", ASCENDING), ("kind", ASCENDING), ("status", ASCENDING)])
    profiles = collections.get(COLLECTION_SHADOW_PROFILES)
    if profiles is not None:
        profiles.create_index([("profile_id", ASCENDING)], unique=True)
        profiles.create_index([("owner_user_id", ASCENDING), ("enabled", ASCENDING)])
    shadow_jobs = collections.get(COLLECTION_SHADOW_JOBS)
    if shadow_jobs is not None:
        shadow_jobs.create_index([("created_at", DESCENDING)])
        shadow_jobs.create_index([("model_id", ASCENDING), ("trade_date", DESCENDING)])
    models = collections.get(COLLECTION_MODELS)
    if models is not None:
        models.create_index([("state", ASCENDING)])
        models.create_index([("family_id", ASCENDING)])
        models.create_index([("index_code", ASCENDING)])
        models.create_index([("owner_user_id", ASCENDING), ("visibility", ASCENDING)])
    inc_jobs = collections.get(COLLECTION_FACTOR_INCREMENTAL_JOBS)
    if inc_jobs is not None:
        inc_jobs.create_index([("job_id", ASCENDING)], unique=True)
        inc_jobs.create_index([("status", ASCENDING), ("created_at", ASCENDING)])
        inc_jobs.create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])
    inc_results = collections.get(COLLECTION_FACTOR_INCREMENTAL_RESULTS)
    if inc_results is not None:
        inc_results.create_index([("result_id", ASCENDING)], unique=True)
        inc_results.create_index([("job_id", ASCENDING)])
