"""Held-out eval image exclusion helpers."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from zhdata.data.identity import canonical_image_key, collect_identity_keys, normalize_key
from zhdata.utils.io import read_json_or_jsonl


def build_eval_excluder(paths: Sequence[str], dataset_root: str) -> dict[str, Any]:
    image_root = os.path.join(dataset_root, "images")
    original_ids: set[str] = set()
    image_keys: set[str] = set()
    records_read = 0
    missing_paths: list[str] = []
    for path in paths:
        if not path:
            continue
        if not os.path.exists(path):
            missing_paths.append(path)
            continue
        for record in read_json_or_jsonl(path):
            identities = collect_identity_keys(record, image_root=image_root)
            original_ids.update(identities["original_ids"])
            image_keys.update(identities["image_keys"])
            records_read += 1
    return {"paths": list(paths), "missing_paths": missing_paths, "records_read": records_read, "original_ids": original_ids, "image_keys": image_keys}


def is_eval_excluded(record: Mapping[str, Any], excluder: Mapping[str, Any], dataset_root: str | None = None) -> bool:
    if not excluder.get("paths"):
        return False
    original_id = normalize_key(record.get("original_id"))
    if original_id and original_id in excluder.get("original_ids", set()):
        return True
    image_root = os.path.join(dataset_root, "images") if dataset_root else None
    image_key = canonical_image_key(record.get("image_rel") or record.get("image"), image_root=image_root)
    return bool(image_key and image_key in excluder.get("image_keys", set()))


def excluder_summary(excluder: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "paths": list(excluder.get("paths", [])),
        "missing_paths": list(excluder.get("missing_paths", [])),
        "records_read": int(excluder.get("records_read", 0)),
        "original_ids": len(excluder.get("original_ids", set())),
        "image_keys": len(excluder.get("image_keys", set())),
    }