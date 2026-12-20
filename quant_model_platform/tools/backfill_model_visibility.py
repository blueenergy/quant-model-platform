"""Backfill M1 ownership/visibility fields on legacy model documents.

Dry-run is the default: it prints what would change and writes nothing.
``--apply`` first dumps the affected documents with ``bson.json_util`` (so
datetimes/ObjectIds round-trip correctly), then updates:

- ``quant_ml.models``: ``visibility=public`` (legacy scope) and
  ``owner_user_id`` derived from ``owner_user_ids[0]`` or the linked training
  job's ``user_id`` when missing.
- ``quant_ml.prediction_sets`` / ``quant_ml.model_shadow_profiles``:
  ``visibility=public`` and ``owner_user_id`` inherited from the parent model
  when missing.

Existing ``visibility`` values are never changed. New models written by the
training worker are already private; this script only touches documents that
predate the fields.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from bson import json_util
from pymongo import UpdateOne

from quant_model_platform.config import PlatformConfig
from quant_model_platform.db import (
    COLLECTION_MODELS,
    COLLECTION_PREDICTION_SETS,
    COLLECTION_SHADOW_PROFILES,
    get_ml_collections,
)

_LEGACY_MISSING = [
    {"visibility": {"$exists": False}},
    {"visibility": None},
]


def _model_owner(model_doc: Dict[str, Any], jobs) -> Optional[str]:
    owner = str(model_doc.get("owner_user_id") or "").strip()
    if owner:
        return owner
    for value in model_doc.get("owner_user_ids") or []:
        text = str(value or "").strip()
        if text:
            return text
    model_id = model_doc.get("model_id") or model_doc.get("_id")
    if jobs is not None and model_id:
        job = jobs.find_one(
            {"params.model_id": str(model_id), "user_id": {"$exists": True}},
            {"_id": 0, "user_id": 1},
        )
        if job and job.get("user_id"):
            return str(job["user_id"])
    return None


def _backup(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json_util.dumps(payload, indent=2, ensure_ascii=False))
    print(f"backup written: {path}")


def run(*, apply: bool, backup_path: Optional[Path] = None) -> Dict[str, Any]:
    collections = get_ml_collections(config=PlatformConfig.from_env())
    models = collections[COLLECTION_MODELS]
    sets = collections.get(COLLECTION_PREDICTION_SETS)
    profiles = collections.get(COLLECTION_SHADOW_PROFILES)
    jobs = collections.get("model_training_jobs")
    now = datetime.utcnow()

    model_ops: List[UpdateOne] = []
    model_updates: List[Dict[str, Any]] = []
    owners: Dict[str, Optional[str]] = {}
    for doc in models.find(
        {
            "$or": [
                *_LEGACY_MISSING,
                {"owner_user_id": {"$exists": False}},
                {"owner_user_id": None},
            ]
        }
    ):
        model_id = str(doc.get("model_id") or doc.get("_id") or "")
        if not model_id:
            continue
        owner = _model_owner(doc, jobs)
        owners[model_id] = owner
        fields: Dict[str, Any] = {}
        if str(doc.get("visibility") or "").strip().lower() not in ("private", "public"):
            fields["visibility"] = "public"
        if owner and not str(doc.get("owner_user_id") or "").strip():
            fields["owner_user_id"] = owner
        if not fields:
            continue
        fields["updated_at"] = now
        model_ops.append(UpdateOne({"_id": doc.get("_id")}, {"$set": fields}))
        model_updates.append({"model_id": model_id, **fields})

    def _child_ops(coll, kind: str):
        if coll is None:
            return []
        ops: List[UpdateOne] = []
        rows: List[Dict[str, Any]] = []
        for doc in coll.find(
            {
                "$or": [
                    *_LEGACY_MISSING,
                    {"owner_user_id": {"$exists": False}},
                    {"owner_user_id": None},
                ]
            }
        ):
            model_id = str(doc.get("model_id") or "")
            if not model_id:
                continue
            owner = owners.get(model_id)
            if owner is None:
                model = models.find_one(
                    {"$or": [{"_id": model_id}, {"model_id": model_id}]}
                )
                if model is not None:
                    owner = _model_owner(model, jobs)
                    owners[model_id] = owner
            fields: Dict[str, Any] = {}
            if str(doc.get("visibility") or "").strip().lower() not in ("private", "public"):
                fields["visibility"] = "public"
            if owner and not str(doc.get("owner_user_id") or "").strip():
                fields["owner_user_id"] = owner
            if not fields:
                continue
            fields["updated_at"] = now
            ops.append(UpdateOne({"_id": doc.get("_id")}, {"$set": fields}))
            rows.append(
                {
                    "id": doc.get("prediction_set_id")
                    or doc.get("profile_id")
                    or doc.get("_id"),
                    "model_id": model_id,
                    **fields,
                }
            )
        if kind:
            print(f"{kind}: {len(rows)} document(s) to update")
        return ops, rows

    result = _child_ops(sets, "prediction_sets")
    set_ops, set_updates = (result[0], result[1]) if result else ([], [])
    result = _child_ops(profiles, "model_shadow_profiles")
    profile_ops, profile_updates = (result[0], result[1]) if result else ([], [])

    summary = {
        "models": len(model_ops),
        "prediction_sets": len(set_ops),
        "model_shadow_profiles": len(profile_ops),
        "model_updates": model_updates,
        "prediction_set_updates": set_updates,
        "model_shadow_profile_updates": profile_updates,
        "applied": False,
    }
    print(
        "would update: models=%s prediction_sets=%s profiles=%s"
        % (len(model_ops), len(set_ops), len(profile_ops))
    )
    if not apply:
        print("dry-run only; pass --apply to write (a json_util backup is written first)")
        return summary

    backup = backup_path or Path(
        f"model_visibility_backup_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    )
    _backup(
        backup,
        {
            "models": [
                models.find_one({"_id": op._filter.get("_id")})
                for op in model_ops
            ],
            "prediction_sets": [
                sets.find_one({"_id": op._filter.get("_id")}) for op in set_ops
            ]
            if sets is not None
            else [],
            "model_shadow_profiles": [
                profiles.find_one({"_id": op._filter.get("_id")})
                for op in profile_ops
            ]
            if profiles is not None
            else [],
        },
    )
    if model_ops:
        models.bulk_write(model_ops, ordered=False)
    if set_ops and sets is not None:
        sets.bulk_write(set_ops, ordered=False)
    if profile_ops and profiles is not None:
        profiles.bulk_write(profile_ops, ordered=False)
    summary["applied"] = True
    summary["backup_path"] = str(backup)
    print(
        "applied: models=%s prediction_sets=%s profiles=%s"
        % (len(model_ops), len(set_ops), len(profile_ops))
    )
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="write changes (default: dry-run)")
    parser.add_argument("--backup", type=Path, default=None, help="backup output path")
    args = parser.parse_args(argv)
    run(apply=args.apply, backup_path=args.backup)
    return 0


if __name__ == "__main__":
    sys.exit(main())
