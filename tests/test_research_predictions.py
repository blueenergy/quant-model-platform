from pathlib import Path

import pandas as pd
import pytest

from quant_model_platform.db import (
    COLLECTION_MODELS,
    COLLECTION_PREDICTION_SETS,
    COLLECTION_PREDICTIONS,
)
from quant_model_platform.training.research_predictions import (
    persist_training_research_predictions,
    research_prediction_set_id,
)


def _matches(doc, query):
    for key, expected in (query or {}).items():
        if key == "$or":
            if not any(_matches(doc, item) for item in expected):
                return False
            continue
        if isinstance(expected, dict):
            if "$ne" in expected and doc.get(key) == expected["$ne"]:
                return False
            continue
        if doc.get(key) != expected:
            return False
    return True


class _Coll:
    def __init__(self, docs=None):
        self.docs = list(docs or [])

    def find_one(self, query, projection=None):
        for doc in self.docs:
            if _matches(doc, query):
                return dict(doc)
        return None

    def delete_many(self, query):
        before = len(self.docs)
        self.docs = [doc for doc in self.docs if not _matches(doc, query)]
        return type("Result", (), {"deleted_count": before - len(self.docs)})()

    def insert_many(self, docs):
        self.docs.extend(dict(doc) for doc in docs)

    def insert_one(self, doc):
        self.docs.append(dict(doc))

    def update_one(self, query, update):
        for doc in self.docs:
            if _matches(doc, query):
                doc.update(update.get("$set") or {})
                return


def _frame(dates=("20250102", "20250103")):
    rows = []
    for index, trade_date in enumerate(dates):
        rows.append(
            {
                "trade_date": trade_date,
                "ts_code": "000001.SZ",
                "score": 0.1 + index,
                "fold_id": index,
            }
        )
    return pd.DataFrame(rows)


def _job(job_id="job-1", result_id="result-1"):
    return {
        "job_id": job_id,
        "user_id": "u1",
        "params": {
            "model_id": "research-private",
            "index_code": "csi1000",
            "train_days": 500,
        },
    }


def _result(tmp_path: Path, result_id="result-1", dates=None):
    path = tmp_path / f"{result_id}.parquet"
    _frame(dates or ("20250102", "20250103")).to_parquet(path, index=False)
    return {
        "result_id": result_id,
        "snapshot_id": "snap-1",
        "oos_predictions_uri": str(path),
    }


def _collections(tmp_path):
    models = _Coll(
        [
            {
                "_id": "research-private",
                "model_id": "research-private",
                "state": "research",
                "owner_user_id": "u1",
                "visibility": "private",
            }
        ]
    )
    return models, {
        COLLECTION_MODELS: models,
        COLLECTION_PREDICTIONS: _Coll(),
        COLLECTION_PREDICTION_SETS: _Coll(),
    }


def test_persist_registers_private_research_set(tmp_path: Path):
    models, collections = _collections(tmp_path)

    summary = persist_training_research_predictions(
        collections, _job(), _result(tmp_path)
    )

    assert summary["prediction_set_id"] == research_prediction_set_id(
        "research-private"
    )
    assert summary["visibility"] == "private"
    assert summary["owner_user_id"] == "u1"
    assert summary["kind"] == "research"
    assert summary["date_count"] == 2
    assert summary["prediction_count"] == 2

    rows = collections[COLLECTION_PREDICTIONS].docs
    assert len(rows) == 2
    assert {row["prediction_set_id"] for row in rows} == {"ps-research-research-private"}
    assert all(row["research"] is True and row["shadow"] is False for row in rows)
    assert all(row["source"] == "training_walk_forward" for row in rows)
    assert sorted(row["fold_id"] for row in rows) == [0, 1]
    # Ownership lives on the prediction set, not on every prediction row.
    assert all("owner_user_id" not in row for row in rows)

    set_doc = collections[COLLECTION_PREDICTION_SETS].docs[0]
    assert set_doc["_id"] == "ps-research-research-private"
    assert set_doc["kind"] == "research"
    assert set_doc["status"] == "active"
    assert set_doc["visibility"] == "private"
    assert set_doc["owner_user_id"] == "u1"
    assert set_doc["first_trade_date"] == "20250102"
    assert set_doc["last_trade_date"] == "20250103"

    model_doc = models.docs[0]
    assert model_doc["prediction_sets"][0]["prediction_set_id"] == (
        "ps-research-research-private"
    )
    assert model_doc["prediction_sets"][0]["visibility"] == "private"


def test_persist_retry_same_job_replaces_rows(tmp_path: Path):
    _, collections = _collections(tmp_path)
    result = _result(tmp_path)

    persist_training_research_predictions(collections, _job(), result)
    persist_training_research_predictions(collections, _job(), result)

    assert len(collections[COLLECTION_PREDICTIONS].docs) == 2
    assert len(collections[COLLECTION_PREDICTION_SETS].docs) == 1


def test_persist_refuses_another_job_claiming_same_set(tmp_path: Path):
    _, collections = _collections(tmp_path)
    persist_training_research_predictions(collections, _job(), _result(tmp_path))

    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        persist_training_research_predictions(
            collections,
            _job(job_id="job-2", result_id="result-2"),
            _result(tmp_path, result_id="result-2"),
        )


def test_legacy_model_without_visibility_gets_public_set(tmp_path: Path):
    models, collections = _collections(tmp_path)
    models.docs[0].pop("visibility")
    models.docs[0]["owner_user_id"] = None

    summary = persist_training_research_predictions(
        collections, _job(), _result(tmp_path)
    )

    assert summary["visibility"] == "public"
    assert summary["owner_user_id"] == "u1"


class _Queue:
    def __init__(self):
        self.completed = []
        self.failed = []

    def heartbeat(self, *args, **kwargs):
        return None

    def complete(self, job_id, **fields):
        self.completed.append((job_id, fields))

    def fail(self, job_id, exc):
        self.failed.append((job_id, str(exc)))


def test_training_worker_persists_research_predictions(monkeypatch):
    from quant_model_platform.workers import process_jobs

    _, collections = _collections(Path("/tmp"))
    collections["model_training_results"] = _Coll()
    queue = _Queue()
    calls = []

    monkeypatch.setattr(
        process_jobs,
        "run_training_job",
        lambda params, parquet_root=None, config=None: {
            "result_id": "result-1",
            "oos_predictions_uri": "/tmp/oos.parquet",
        },
    )
    monkeypatch.setattr(
        process_jobs, "get_ml_collections", lambda config=None: collections
    )
    monkeypatch.setattr(
        process_jobs, "register_trained_model", lambda *args, **kwargs: "m"
    )
    monkeypatch.setattr(
        process_jobs,
        "persist_training_research_predictions",
        lambda coll, job, result, config=None: calls.append(
            (job["job_id"], result["result_id"])
        ),
    )

    outcome = process_jobs.process_model_training_job(
        _job(),
        queue,
        heartbeat_seconds=3600,
    )

    assert outcome["status"] == "completed"
    assert queue.completed
    assert calls == [("job-1", "result-1")]
