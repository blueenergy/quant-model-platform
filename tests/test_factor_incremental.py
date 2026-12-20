from pathlib import Path

import pandas as pd
import pytest

from quant_model_platform.config import PlatformConfig
from quant_model_platform.training import factor_incremental as mod
from quant_model_platform.workers import factor_incremental as worker


def _payload(**overrides):
    payload = {
        "index_code": "csi1000",
        "start_date": "2020-01-01",
        "end_date": "2024-12-31",
        "feature_set": "raw",
        "baseline_features": list(mod.DEFAULT_BASELINE_FEATURES),
        "candidate_features": ["cyq_conc"],
    }
    payload.update(overrides)
    return payload


def _config(tmp_path: Path) -> PlatformConfig:
    return PlatformConfig(
        mongo_uri="mongodb://localhost:27017",
        quant_ml_db="quant_ml",
        mongo_db="finance",
        data_db_name="quant_data",
        parquet_root=str(tmp_path),
        s3_bucket="",
        s3_prefix="quant_ml",
        runtime="local",
        worker_pool="",
    )


def test_validate_payload_normalizes_defaults():
    params = mod.validate_incremental_payload(_payload(top_k=[50, 20, 20]))

    assert params["start_date"] == "20200101"
    assert params["feature_set"] == "raw"
    assert params["candidate_features"] == ["cyq_conc"]
    assert params["top_k"] == [20, 50]
    assert params["train_days"] == 500
    assert params["expanding"] is False


def test_validate_expanding_uses_min_train_days():
    payload = _payload(
        start_date="2024-01-01",
        end_date="2025-02-01",
        train_days=500,
        min_train_days=250,
        expanding=True,
    )
    params = mod.validate_incremental_payload(payload)

    assert params["expanding"] is True
    assert params["min_train_days"] == 250


@pytest.mark.parametrize(
    "overrides",
    [
        {"candidate_features": ["not_a_feature"]},
        {"candidate_features": ["momentum_20d"]},
        {"candidate_features": []},
        {"feature_set": "legacy"},
        {"start_date": "20240101", "end_date": "20241231"},
        {"candidate_features": [f"x{i}" for i in range(21)]},
    ],
)
def test_validate_payload_rejects_bad_requests(overrides):
    with pytest.raises(ValueError):
        mod.validate_incremental_payload(_payload(**overrides))


class _FakeClient:
    def __init__(self, *args, **kwargs):
        pass

    def close(self):
        pass


def test_run_job_uses_paired_baseline_and_treatment(monkeypatch, tmp_path):
    captured = {}
    records = []
    for fold in range(3):
        for set_name, ic, excess in (
            ("baseline", 0.02, 0.001),
            ("treatment", 0.03, 0.002),
        ):
            records.append(
                {
                    "index_code": "csi1000",
                    "window": "rolling_500",
                    "train_days": 500,
                    "fold_id": fold,
                    "set": set_name,
                    "test_start": "20230101",
                    "test_end": "20230131",
                    "n_train_rows": 1000,
                    "n_test_rows": 200,
                    "n_features": 5,
                    "feature_names": list(mod.DEFAULT_BASELINE_FEATURES),
                    "ic_mean": ic,
                    "ic_ir": 0.5,
                    "n_ic_days": 20,
                    "top20_mean": 0.01,
                    "top20_excess": excess,
                    "top50_mean": 0.008,
                    "top50_excess": excess / 2,
                }
            )

    def fake_run_pool(index_code, **kwargs):
        captured["index_code"] = index_code
        captured.update(kwargs)
        fill = {name: 0.9 for name in kwargs["feature_sets"]["treatment"]}
        return records, {
            "index_code": index_code,
            "folds": 3,
            "feature_fill": fill,
        }

    monkeypatch.setattr(mod, "_run_pool", fake_run_pool)
    monkeypatch.setattr(mod, "MongoClient", _FakeClient)

    result = mod.run_factor_incremental_job(
        _payload(), job_id="job-1", config=_config(tmp_path)
    )

    assert captured["factor_parquet"] is None
    assert captured["feature_set"] == "raw"
    assert captured["feature_sets"] == {
        "baseline": list(mod.DEFAULT_BASELINE_FEATURES),
        "treatment": list(mod.DEFAULT_BASELINE_FEATURES) + ["cyq_conc"],
    }
    assert result["result_id"].startswith("factor_incremental_")
    assert result["job_id"] == "job-1"
    assert result["aggregate"][0]["set_name"] == "treatment"
    assert result["aggregate"][0]["delta_ic_mean"] == pytest.approx(0.01)
    assert result["aggregate"][0]["verdict"]
    assert len(result["per_fold"]) == 6


@pytest.mark.parametrize("candidate_fill", [None, 0.0, float("nan")])
def test_run_job_rejects_unpopulated_feature(monkeypatch, tmp_path, candidate_fill):
    records = [
        {
            "fold_id": 0,
            "set": name,
            "ic_mean": 0.02,
            "top20_excess": 0.001,
        }
        for name in ("baseline", "treatment")
    ]
    fill = {"momentum_20d": 0.9}
    if candidate_fill is not None:
        fill["cyq_conc"] = candidate_fill
    monkeypatch.setattr(
        mod,
        "_run_pool",
        lambda index_code, **kwargs: (
            records,
            {"folds": 1, "feature_fill": fill},
        ),
    )
    monkeypatch.setattr(mod, "MongoClient", _FakeClient)

    with pytest.raises(ValueError) as exc:
        mod.run_factor_incremental_job(
            _payload(candidate_features=["cyq_conc"]),
            job_id="job-1",
            config=_config(tmp_path),
        )
    assert "cyq_conc" in str(exc.value)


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


class _Coll:
    def __init__(self):
        self.docs = []

    def insert_one(self, doc):
        self.docs.append(dict(doc))


def test_worker_persists_result_and_completes_job(monkeypatch):
    collections = {"factor_incremental_results": _Coll()}
    queue = _Queue()
    monkeypatch.setattr(worker, "get_ml_collections", lambda config=None: collections)
    monkeypatch.setattr(
        worker,
        "run_factor_incremental_job",
        lambda params, job_id, config=None, heartbeat=None: {
            "result_id": "r1",
            "job_id": job_id,
            "index_code": "csi1000",
            "feature_set": "raw",
            "baseline_features": list(mod.DEFAULT_BASELINE_FEATURES),
            "candidate_features": ["cyq_conc"],
            "meta": {"folds": 3},
            "verdicts": [{"set_name": "treatment", "verdict": "PROMISING"}],
        },
    )

    outcome = worker.process_factor_incremental_job(
        {"job_id": "job-1", "params": _payload()},
        queue,
        config=_config(Path("/tmp")),
        heartbeat_seconds=3600,
    )

    assert outcome["status"] == "completed"
    assert len(collections["factor_incremental_results"].docs) == 1
    assert collections["factor_incremental_results"].docs[0]["result_id"] == "r1"
    assert queue.completed[0][0] == "job-1"
    assert queue.completed[0][1]["result_id"] == "r1"
    assert queue.completed[0][1]["artifact"]["folds"] == 3
