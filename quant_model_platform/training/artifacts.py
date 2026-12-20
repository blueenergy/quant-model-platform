"""Persist TrainedModel to S3 or local path (joblib)."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Optional

import pandas as pd

from quant_model_platform.config import PlatformConfig
from quant_model_platform.storage.s3 import (
    download_file,
    ensure_local_parquet,
    is_s3_uri,
    should_use_s3_parquet,
    upload_file,
)
from quant_model_platform.training.models import TrainedModel

log = logging.getLogger(__name__)


def artifact_object_key(result_id: str, *, prefix: str) -> str:
    base = prefix.strip("/") or "quant_ml"
    return f"{base}/artifacts/{result_id}.joblib"


def artifact_uri_for_result(result_id: str, config: Optional[PlatformConfig] = None) -> str:
    from quant_model_platform.storage.s3 import _setting

    cfg = config or PlatformConfig.from_env()
    if should_use_s3_parquet(config=cfg):
        bucket = _setting("BUCKET")
        key = artifact_object_key(result_id, prefix=cfg.s3_prefix)
        return f"s3://{bucket}/{key}"
    root = Path(cfg.parquet_root) / "artifacts"
    root.mkdir(parents=True, exist_ok=True)
    return str(root / f"{result_id}.joblib")


def save_trained_model(model: TrainedModel, path_or_uri: str) -> str:
    import joblib

    if is_s3_uri(path_or_uri):
        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            joblib.dump(model, tmp_path)
            upload_file(tmp_path, path_or_uri)
        finally:
            tmp_path.unlink(missing_ok=True)
        return path_or_uri
    path = Path(path_or_uri)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    log.info("saved model artifact to %s", path)
    return str(path)


def oos_predictions_uri_for_result(result_id: str, config: Optional[PlatformConfig] = None) -> str:
    """Return the durable URI for a training job's walk-forward OOS predictions."""
    from quant_model_platform.storage.s3 import _setting

    cfg = config or PlatformConfig.from_env()
    if should_use_s3_parquet(config=cfg):
        bucket = _setting("BUCKET")
        base = cfg.s3_prefix.strip("/") or "quant_ml"
        return f"s3://{bucket}/{base}/oos/{result_id}.parquet"
    root = Path(cfg.parquet_root) / "oos"
    root.mkdir(parents=True, exist_ok=True)
    return str(root / f"{result_id}.parquet")


def save_oos_predictions(
    frame: pd.DataFrame,
    result_id: str,
    config: Optional[PlatformConfig] = None,
) -> str:
    """Persist walk-forward OOS rows as Parquet (local or S3)."""
    uri = oos_predictions_uri_for_result(result_id, config=config)
    if is_s3_uri(uri):
        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            frame.to_parquet(tmp_path, index=False)
            upload_file(tmp_path, uri)
        finally:
            tmp_path.unlink(missing_ok=True)
        return uri
    path = Path(uri)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    log.info("saved walk-forward OOS predictions to %s (%s rows)", path, len(frame))
    return str(path)


def load_oos_predictions(uri: str, *, cache_root: Path) -> pd.DataFrame:
    if not str(uri or "").strip():
        raise ValueError("oos predictions uri is empty")
    local = ensure_local_parquet(str(uri), cache_root=cache_root)
    if not local.is_file():
        raise FileNotFoundError(f"OOS predictions not found: {uri}")
    return pd.read_parquet(local)


def load_trained_model(path_or_uri: str, *, cache_root: Path) -> TrainedModel:
    import joblib

    if is_s3_uri(path_or_uri):
        bucket_key = path_or_uri.replace("s3://", "").replace("/", "__")
        local = cache_root / "artifacts" / bucket_key
        if not local.is_file():
            download_file(path_or_uri, local)
        path = local
    else:
        path = Path(path_or_uri)
    if not path.is_file():
        raise FileNotFoundError(f"model artifact not found: {path_or_uri}")
    model = joblib.load(path)
    if not isinstance(model, TrainedModel):
        raise TypeError(f"expected TrainedModel, got {type(model)}")
    return model
