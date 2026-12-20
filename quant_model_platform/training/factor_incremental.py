"""Model-level factor incremental A/B jobs.

Wraps the paired walk-forward experiment in
``quant_model_platform.tools.factor_incremental_experiment`` as a queued job.
The v1 surface uses features already populated by the production panel
(``feature_set="raw"``); arbitrary external factor snapshots remain a CLI-only
path until a shared snapshot pipeline exists.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from pymongo import MongoClient

from quant_model_platform.config import PlatformConfig
from quant_model_platform.dataset.features import RAW_FEATURE_REGISTRY
from quant_model_platform.tools.factor_incremental_experiment import (
    LABEL_COL,
    _paired_summary,
    _run_pool,
    _verdict,
)

INDEX_CODES = ("hs300", "a500", "csi1000", "csi2000")
RAW_FEATURES = [entry.name for entry in RAW_FEATURE_REGISTRY]
RAW_FEATURE_SET = set(RAW_FEATURES)
DEFAULT_BASELINE_FEATURES = [
    "momentum_20d",
    "momentum_60d",
    "volatility_20d",
    "turnover_20d",
    "log_market_cap",
]
DEFAULT_TOP_K = [20, 50]
MAX_CANDIDATES = 20
MAX_BASELINE = 30
MIN_TRAIN_DAYS = 60
MAX_TRAIN_DAYS = 1500
MIN_TEST_DAYS = 5
MAX_TEST_DAYS = 60
MIN_PURGE_DAYS = 21
MAX_PURGE_DAYS = 120
MAX_SPAN_DAYS = 8 * 366


def _normalize_date(value: Any, field: str) -> str:
    text = str(value or "").replace("-", "").replace("/", "").strip()
    if len(text) != 8 or not text.isdigit():
        raise ValueError(f"{field} must be YYYYMMDD or YYYY-MM-DD")
    from datetime import datetime

    try:
        datetime.strptime(text, "%Y%m%d")
    except ValueError as exc:
        raise ValueError(f"invalid {field}: {value}") from exc
    return text


def _feature_list(value: Any, field: str) -> List[str]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{field} must be a non-empty list")
    out: List[str] = []
    seen: set[str] = set()
    for raw in value:
        name = str(raw or "").strip()
        if name not in RAW_FEATURE_SET:
            raise ValueError(f"unknown raw feature in {field}: {raw!r}")
        if name in seen:
            raise ValueError(f"duplicate feature in {field}: {name}")
        seen.add(name)
        out.append(name)
    return out


def validate_incremental_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize a queued incremental A/B request."""
    index_code = str(payload.get("index_code") or "csi1000").strip().lower()
    if index_code not in INDEX_CODES:
        raise ValueError(f"unsupported index_code: {index_code}")
    start_date = _normalize_date(payload.get("start_date"), "start_date")
    end_date = _normalize_date(payload.get("end_date"), "end_date")
    if start_date > end_date:
        raise ValueError("start_date must be <= end_date")
    from datetime import datetime

    span_days = (datetime.strptime(end_date, "%Y%m%d") - datetime.strptime(start_date, "%Y%m%d")).days
    if span_days > MAX_SPAN_DAYS:
        raise ValueError(f"date span exceeds {MAX_SPAN_DAYS // 366} years")

    feature_set = str(payload.get("feature_set") or "raw").strip().lower()
    if feature_set != "raw":
        raise ValueError(
            "only feature_set='raw' is supported for queued incremental jobs; "
            "external factor snapshots remain CLI-only"
        )
    baseline = _feature_list(payload.get("baseline_features"), "baseline_features")
    candidates = _feature_list(payload.get("candidate_features"), "candidate_features")
    if len(baseline) > MAX_BASELINE:
        raise ValueError(f"baseline_features supports at most {MAX_BASELINE} entries")
    if len(candidates) > MAX_CANDIDATES:
        raise ValueError(f"candidate_features supports at most {MAX_CANDIDATES} entries")
    overlap = sorted(set(baseline) & set(candidates))
    if overlap:
        raise ValueError(f"candidate_features overlap baseline_features: {', '.join(overlap)}")

    def _int(name: str, default: int, low: int, high: int) -> int:
        raw = payload.get(name, default)
        if isinstance(raw, bool) or raw is None:
            raise ValueError(f"{name} must be an integer")
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer") from exc
        if value < low or value > high:
            raise ValueError(f"{name} must be in [{low}, {high}]")
        return value

    train_days = _int("train_days", 500, MIN_TRAIN_DAYS, MAX_TRAIN_DAYS)
    test_days = _int("test_days", 20, MIN_TEST_DAYS, MAX_TEST_DAYS)
    purge_days = _int("purge_days", 60, MIN_PURGE_DAYS, MAX_PURGE_DAYS)
    expanding = payload.get("expanding", False)
    if not isinstance(expanding, bool):
        raise ValueError("expanding must be a boolean")
    min_train_days = _int("min_train_days", 250, MIN_TRAIN_DAYS, MAX_TRAIN_DAYS)
    num_boost_round = _int("num_boost_round", 50, 10, 500)
    seed = _int("seed", 42, 0, 2**31 - 1)
    top_k_raw = payload.get("top_k") or DEFAULT_TOP_K
    if not isinstance(top_k_raw, (list, tuple)) or not top_k_raw:
        raise ValueError("top_k must be a non-empty list")
    top_k = sorted({int(value) for value in top_k_raw})
    if any(value <= 0 for value in top_k) or len(top_k) > 3:
        raise ValueError("top_k supports 1-3 positive integers")

    base_train_days = min_train_days if expanding else train_days
    required_days = base_train_days + max(purge_days, MIN_PURGE_DAYS) + 3 * test_days
    if span_days < required_days:
        raise ValueError(
            f"date span {span_days} days is shorter than the {required_days} days "
            "needed for three walk-forward folds"
        )
    return {
        "index_code": index_code,
        "start_date": start_date,
        "end_date": end_date,
        "feature_set": feature_set,
        "baseline_features": baseline,
        "candidate_features": candidates,
        "train_days": train_days,
        "test_days": test_days,
        "purge_days": purge_days,
        "expanding": expanding,
        "min_train_days": min_train_days,
        "top_k": top_k,
        "num_boost_round": num_boost_round,
        "seed": seed,
        "min_train_rows": _int("min_train_rows", 500, 50, 5000),
        "min_test_rows": _int("min_test_rows", 100, 10, 2000),
    }


def run_factor_incremental_job(
    payload: Dict[str, Any],
    *,
    job_id: str,
    config: Optional[PlatformConfig] = None,
    heartbeat=None,
) -> Dict[str, Any]:
    """Run one paired baseline-vs-treatment walk-forward experiment."""
    params = validate_incremental_payload(payload)
    cfg = config or PlatformConfig.from_env()
    work_dir = Path(cfg.parquet_root) / "factor_incremental" / str(job_id)
    work_dir.mkdir(parents=True, exist_ok=True)
    if heartbeat is not None:
        heartbeat("factor_incremental", "building production panel and running paired folds")
    feature_sets = {
        "baseline": list(params["baseline_features"]),
        "treatment": list(params["baseline_features"]) + list(params["candidate_features"]),
    }
    lgb_params = {
        "objective": "regression",
        "metric": "l2",
        "verbosity": -1,
        "num_leaves": 15,
        "learning_rate": 0.05,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "deterministic": True,
        "num_threads": 4,
        "seed": params["seed"],
        "num_boost_round": params["num_boost_round"],
    }
    client = MongoClient(cfg.mongo_uri, tz_aware=True)
    try:
        records, meta = _run_pool(
            params["index_code"],
            factor_parquet=None,
            feature_set=params["feature_set"],
            start_date=params["start_date"],
            end_date=params["end_date"],
            config=cfg,
            client=client,
            work_dir=work_dir,
            feature_sets=feature_sets,
            train_days=params["train_days"],
            test_days=params["test_days"],
            purge_days=params["purge_days"],
            expanding=params["expanding"],
            min_train_days=params["min_train_days"],
            windows=None,
            first_test_index=None,
            top_ks=params["top_k"],
            label_col=LABEL_COL,
            lgb_params=lgb_params,
            min_train_rows=params["min_train_rows"],
            min_test_rows=params["min_test_rows"],
            label_transform="rank",
            universe_filter=True,
            clip_quantile=0.01,
        )
    finally:
        client.close()

    requested = sorted(set(params["baseline_features"]) | set(params["candidate_features"]))
    fill = meta.get("feature_fill") or {}
    missing = [name for name in requested if not (fill.get(name) or 0) > 0]
    if missing:
        raise ValueError(
            "requested features have no populated values in the production panel: "
            + ", ".join(missing)
        )
    if not records:
        raise RuntimeError("no walk-forward folds produced any results")

    per_fold = pd.DataFrame(records)
    paired = _paired_summary(per_fold, "baseline")
    if paired.empty:
        raise RuntimeError("baseline and treatment did not share any folds")
    aggregate: List[Dict[str, Any]] = []
    for row in paired.to_dict(orient="records"):
        row["index_code"] = params["index_code"]
        row["verdict"] = _verdict(row)
        aggregate.append(row)
    if heartbeat is not None:
        heartbeat("factor_incremental", f"completed {len(per_fold)} fold-set rows")

    result_id = f"factor_incremental_{uuid.uuid4().hex[:12]}"
    return {
        "result_id": result_id,
        "job_id": job_id,
        "index_code": params["index_code"],
        "feature_set": params["feature_set"],
        "baseline_features": params["baseline_features"],
        "candidate_features": params["candidate_features"],
        "params": params,
        "meta": meta,
        "aggregate": aggregate,
        "per_fold": per_fold.to_dict(orient="records"),
        "verdicts": [
            {
                "set_name": row.get("set_name"),
                "verdict": row.get("verdict"),
                "delta_ic_mean": row.get("delta_ic_mean"),
                "t_ic_mean": row.get("t_ic_mean"),
                "mde80_ic_mean": row.get("mde80_ic_mean"),
            }
            for row in aggregate
        ],
        "note": (
            "paired walk-forward baseline vs baseline+candidates; "
            "|delta_ic_mean| < mde80_ic_mean is reported as INCONCLUSIVE"
        ),
    }
