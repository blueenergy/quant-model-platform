from types import SimpleNamespace

import pandas as pd
import pytest

from quant_model_platform.shadow.batch import assert_model_features
from quant_model_platform.training.models import TrainedModel
from quant_model_platform.workers import shadow_loop


def _model(features):
    return TrainedModel(
        kind="lightgbm", feature_names=list(features), artifact={}, params={}
    )


def test_assert_model_features_passes_when_all_populated():
    day = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    assert_model_features(day, _model(["a", "b"]), "m")


def test_assert_model_features_rejects_missing_column():
    day = pd.DataFrame({"a": [1.0]})
    with pytest.raises(ValueError, match="not populated"):
        assert_model_features(day, _model(["a", "b"]), "m")


def test_assert_model_features_rejects_all_nan_column():
    day = pd.DataFrame({"a": [1.0], "b": [float("nan")]})
    with pytest.raises(ValueError, match="not populated"):
        assert_model_features(day, _model(["a", "b"]), "m")


def test_shadow_loop_continues_after_one_profile_fails(monkeypatch):
    collections = {}
    monkeypatch.setattr(shadow_loop, "get_ml_collections", lambda config: collections)
    monkeypatch.setattr(
        shadow_loop,
        "load_enabled_shadow_profiles",
        lambda cols: [{"profile_id": "bad"}, {"profile_id": "good"}],
    )
    monkeypatch.setattr(
        shadow_loop,
        "resolve_profile_params",
        lambda profile, cols: {"model_id": profile["profile_id"]},
    )
    calls = []

    def fake_run(params, config, collections=None):
        calls.append(params["model_id"])
        if params["model_id"] == "bad":
            raise RuntimeError("boom")
        return {"model_id": "good"}

    monkeypatch.setattr(shadow_loop, "run_shadow_batch", fake_run)

    with pytest.raises(RuntimeError, match="1 shadow profile"):
        shadow_loop.run_all_configured_shadow_batches(SimpleNamespace())

    assert calls == ["bad", "good"]


def test_shadow_loop_filters_profiles_by_model_id(monkeypatch):
    collections = {}
    monkeypatch.setattr(shadow_loop, "get_ml_collections", lambda config: collections)
    monkeypatch.setattr(
        shadow_loop,
        "load_enabled_shadow_profiles",
        lambda cols: [
            {"profile_id": "live", "model_id": "research-csi1000-clean-raw5"},
            {"profile_id": "other", "model_id": "promo-hs300"},
        ],
    )
    monkeypatch.setattr(
        shadow_loop,
        "resolve_profile_params",
        lambda profile, cols: {"model_id": profile["model_id"]},
    )
    calls = []
    monkeypatch.setattr(
        shadow_loop,
        "run_shadow_batch",
        lambda params, config, collections=None: calls.append(params["model_id"]) or {},
    )

    shadow_loop.run_all_configured_shadow_batches(
        SimpleNamespace(), profile_ids=["research-csi1000-clean-raw5"]
    )

    assert calls == ["research-csi1000-clean-raw5"]


def test_shadow_loop_unknown_profile_filter_fails_loudly(monkeypatch):
    collections = {}
    monkeypatch.setattr(shadow_loop, "get_ml_collections", lambda config: collections)
    monkeypatch.setattr(
        shadow_loop,
        "load_enabled_shadow_profiles",
        lambda cols: [{"profile_id": "live", "model_id": "research-csi1000-clean-raw5"}],
    )
    monkeypatch.setattr(shadow_loop, "run_shadow_batch", lambda *a, **k: {})

    with pytest.raises(RuntimeError, match="no enabled shadow profile matches"):
        shadow_loop.run_all_configured_shadow_batches(
            SimpleNamespace(), profile_ids=["missing"]
        )


class _ShadowJobs:
    def __init__(self):
        self.docs = []

    def insert_one(self, doc):
        self.docs.append(dict(doc))

    def update_one(self, query, update):
        for doc in self.docs:
            if all(doc.get(key) == value for key, value in query.items()):
                doc.update(update.get("$set") or {})


def test_shadow_loop_records_running_then_completed_and_failed(monkeypatch):
    jobs = _ShadowJobs()
    collections = {"model_shadow_jobs": jobs}
    monkeypatch.setattr(shadow_loop, "get_ml_collections", lambda config: collections)
    monkeypatch.setattr(shadow_loop, "sync_shadow_profile_states", lambda cols: [])
    monkeypatch.setattr(
        shadow_loop,
        "load_enabled_shadow_profiles",
        lambda cols: [
            {"profile_id": "p-wf", "model_id": "m-wf"},
            {"profile_id": "p-bad", "model_id": "m-bad"},
        ],
    )
    monkeypatch.setattr(
        shadow_loop,
        "resolve_profile_params",
        lambda profile, cols: (
            {
                "model_id": profile["model_id"],
                "index_code": "csi1000",
                "train_mode": "walk_forward_expanding",
            }
            if profile["model_id"] == "m-wf"
            else {"model_id": profile["model_id"], "index_code": "csi1000"}
        ),
    )
    monkeypatch.setattr(shadow_loop, "latest_price_date", lambda *a, **k: "20261218")
    monkeypatch.setattr(shadow_loop, "refresh_model_health", lambda *a, **k: {})

    def fake_run(params, config, collections=None):
        assert any(
            doc.get("model_id") == params["model_id"] and doc["status"] == "running"
            for doc in jobs.docs
        )
        if params["model_id"] == "m-bad":
            raise RuntimeError("boom")
        return {
            "model_id": "m-wf",
            "index_code": "csi1000",
            "trade_date": "20261218",
            "n_predictions": 1000,
            "refit": True,
            "train_mode": "walk_forward_expanding",
            "train_end": "20261119",
            "n_train_dates": 2867,
            "n_train_rows": 2761222,
            "feature_names": ["momentum_20d"],
        }

    monkeypatch.setattr(shadow_loop, "run_shadow_batch", fake_run)

    with pytest.raises(RuntimeError, match="1 shadow profile"):
        shadow_loop.run_all_configured_shadow_batches(
            SimpleNamespace(), trigger="cron_once", worker_id="shadow-1"
        )

    completed = next(doc for doc in jobs.docs if doc["profile_id"] == "p-wf")
    failed = next(doc for doc in jobs.docs if doc["profile_id"] == "p-bad")
    assert completed["kind"] == "daily_shadow_batch"
    assert completed["execution_mode"] == "walk_forward_refit"
    assert completed["status"] == "completed"
    assert completed["trigger"] == "cron_once"
    assert completed["worker_id"] == "shadow-1"
    assert completed["model_id"] == "m-wf"
    assert completed["trade_date"] == "20261218"
    assert completed["n_predictions"] == 1000
    assert completed["train_mode"] == "walk_forward_expanding"
    assert completed["train_end"] == "20261119"
    assert completed["n_train_dates"] == 2867
    assert completed["completed_at"]
    assert failed["status"] == "failed"
    assert failed["execution_mode"] == "full_sample_refit"
    assert failed["error_message"] == "boom"
    assert failed["completed_at"]


def test_execution_mode_classification():
    assert (
        shadow_loop._execution_mode({"train_mode": "walk_forward_expanding"})
        == "walk_forward_refit"
    )
    assert (
        shadow_loop._execution_mode(
            {"use_saved_artifact": True, "artifact_uri": "/tmp/model.joblib"}
        )
        == "artifact_inference"
    )
    assert shadow_loop._execution_mode({}) == "full_sample_refit"

