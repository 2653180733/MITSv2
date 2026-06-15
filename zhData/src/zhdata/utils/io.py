"""JSON/JSONL and filesystem helpers used by zhData scripts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


def long_path(path: str | os.PathLike[str]) -> str:
    """Return a Windows long-path-safe string without changing POSIX paths."""
    text = os.fspath(path)
    if os.name != "nt":
        return text
    normalized = os.path.abspath(text)
    if normalized.startswith("\\\\?\\"):
        return normalized
    if normalized.startswith("\\\\"):
        return "\\\\?\\UNC\\" + normalized.lstrip("\\")
    return "\\\\?\\" + normalized


def ensure_parent(path: str | os.PathLike[str]) -> None:
    parent = Path(os.fspath(path)).parent
    if str(parent):
        parent.mkdir(parents=True, exist_ok=True)


def ensure_dir(path: str | os.PathLike[str]) -> None:
    Path(os.fspath(path)).mkdir(parents=True, exist_ok=True)


def read_jsonl(path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    with open(long_path(path), "r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                if isinstance(item, dict):
                    yield item


def write_jsonl(records: Iterable[Mapping[str, Any]], path: str | os.PathLike[str]) -> int:
    ensure_parent(path)
    count = 0
    with open(long_path(path), "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_json_or_jsonl(path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    text_path = os.fspath(path)
    if text_path.lower().endswith(".jsonl"):
        yield from read_jsonl(text_path)
        return
    with open(long_path(text_path), "r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                yield item
    elif isinstance(data, dict):
        yield data


def write_json(data: Any, path: str | os.PathLike[str]) -> None:
    ensure_parent(path)
    with open(long_path(path), "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def write_text(lines: Sequence[str] | str, path: str | os.PathLike[str]) -> None:
    ensure_parent(path)
    text = "\n".join(lines) if not isinstance(lines, str) else lines
    with open(long_path(path), "w", encoding="utf-8") as handle:
        handle.write(text)