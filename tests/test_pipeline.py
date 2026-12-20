from pathlib import Path

from quant_model_platform.training.pipeline import run_training_job


def test_training_pipeline_smoke(tmp_path: Path):
    result = run_training_job(
        {
            "index_code": "csi1000",
            "model_kind": "ridge",
            "train_days": 8,
            "test_days": 4,
            "purge_days": 2,
            "n_perm": 20,
        },
        parquet_root=tmp_path,
    )
    assert result["result_id"]
    assert "promotion" in result
    assert result["promotion"].get("reason") != "insufficient_universes"
    assert "artifact_hash" in result
    assert "artifact_uri" in result
    assert result["oos_prediction_count"] >= 0
    assert "oos_predictions_uri" in result


def test_training_pipeline_stages_walk_forward_oos_predictions(tmp_path: Path):
    import pandas as pd

    from quant_model_platform.dataset.builder import build_synthetic_dataset

    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2023-01-02", periods=90)]
    _, manifest = build_synthetic_dataset(dates=dates, parquet_dir=tmp_path / "snapshots")
    result = run_training_job(
        {
            "index_code": "csi1000",
            "model_kind": "ridge",
            "train_days": 20,
            "test_days": 5,
            "purge_days": 25,
            "n_perm": 10,
            "parquet_path": str(manifest.parquet_uri),
        },
        parquet_root=tmp_path,
    )
    assert result["oos_prediction_count"] > 0
    assert result["oos_predictions_uri"]
    stored = Path(result["oos_predictions_uri"])
    assert stored.is_file()
    frame = pd.read_parquet(stored)
    assert list(frame.columns) == ["trade_date", "ts_code", "score", "fold_id"]
    assert frame["trade_date"].str.len().eq(8).all()
    assert result["oos_first_trade_date"] == frame["trade_date"].min()
    assert result["oos_last_trade_date"] == frame["trade_date"].max()
