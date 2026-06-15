"""Canonical image identity helpers for leakage-free eval exclusion."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any


def normalize_key(value: Any) -> str:
    text = str(value or "").replace("\\", "/").strip()
    text = re.sub(r"/+", "/", text)
    return text.rstrip("/").lower()


def canonical_image_key(path: Any, image_root: str | None = None) -> str:
    text = normalize_key(path)
    if not text:
        return ""
    if image_root:
        root = normalize_key(image_root)
        if text.startswith(root + "/"):
            text = text[len(root) + 1 :]
    for marker in ["/data/dataset/images/", "/dataset/images/", "/archives/dataset/images/", "/images/"]:
        if marker in text:
            text = text.split(marker, 1)[1]
            break
    parts = [part for part in text.split("/") if part]
    for index, part in enumerate(parts):
        if re.match(r"^v\d", part):
            return "/".join(parts[index:])
    return text


def collect_identity_keys(record: Mapping[str, Any], image_root: str | None = None) -> dict[str, list[str]]:
    original_ids: list[str] = []
    image_keys: list[str] = []
    for key in ["original_id"]:
        value = record.get(key)
        if value is not None and value != "":
            original_ids.append(normalize_key(value))
    meta = record.get("meta")
    if isinstance(meta, Mapping):
        for key in ["original_id"]:
            value = meta.get(key)
            if value is not None and value != "":
                original_ids.append(normalize_key(value))
        for key in ["image", "image_rel"]:
            image_key = canonical_image_key(meta.get(key), image_root=image_root)
            if image_key:
                image_keys.append(image_key)
    for key in ["image", "image_rel"]:
        image_key = canonical_image_key(record.get(key), image_root=image_root)
        if image_key:
            image_keys.append(image_key)
    images = record.get("images")
    if isinstance(images, str):
        images = [images]
    if isinstance(images, Sequence) and not isinstance(images, (str, bytes)):
        for image in images:
            image_key = canonical_image_key(image, image_root=image_root)
            if image_key:
                image_keys.append(image_key)
    return {"original_ids": sorted(set(original_ids)), "image_keys": sorted(set(image_keys))}