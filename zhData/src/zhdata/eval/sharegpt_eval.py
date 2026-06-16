"""Convert held-out MITS eval records to AutoDL-safe inference JSONL."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from typing import Any

from zhdata.utils.io import read_jsonl, write_json, write_jsonl
from zhdata.utils.paths import AUTODL_DATASET_ROOT, LOCAL_OUTPUTS_ROOT


def image_path_for(record: Mapping[str, Any], autodl_image_root: str) -> str:
    image_rel = str(record.get("image_rel") or "")
    return os.path.join(autodl_image_root, image_rel).replace("\\", "/")


def convert_record(record: Mapping[str, Any], autodl_image_root: str) -> dict[str, Any]:
    item = dict(record)
    question = str(item.get("question") or "").strip()
    item["image"] = image_path_for(item, autodl_image_root)
    item["conversations"] = [{"from": "human", "value": question}]
    item["meta"] = {
        "original_id": item.get("original_id"),
        "image_rel": item.get("image_rel"),
        "scene": item.get("scene"),
        "task": item.get("task"),
        "answer_type": item.get("answer_type"),
    }
    return item


def convert_eval(args: argparse.Namespace) -> dict[str, Any]:
    records = [convert_record(record, args.autodl_image_root) for record in read_jsonl(args.input)]
    write_jsonl(records, args.output)
    summary = {
        "input": args.input,
        "output": args.output,
        "autodl_image_root": args.autodl_image_root,
        "records": len(records),
        "first_image": records[0].get("image") if records else None,
        "tasks": {},
        "scenes": {},
    }
    for record in records:
        task = str(record.get("task") or "unknown")
        scene = str(record.get("scene") or "unknown")
        summary["tasks"][task] = summary["tasks"].get(task, 0) + 1
        summary["scenes"][scene] = summary["scenes"].get(scene, 0) + 1
    write_json(summary, args.summary_json)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_input = os.path.join(LOCAL_OUTPUTS_ROOT, "eval", "eval-balanced-1750.jsonl")
    default_output = os.path.join(LOCAL_OUTPUTS_ROOT, "eval", "eval-balanced-1750_autodl.jsonl")
    default_summary = os.path.join(LOCAL_OUTPUTS_ROOT, "eval", "eval-balanced-1750_autodl_summary.json")
    parser = argparse.ArgumentParser(description="Rewrite zhData eval JSONL image paths for AutoDL inference.")
    parser.add_argument("--input", default=default_input)
    parser.add_argument("--output", default=default_output)
    parser.add_argument("--summary-json", default=default_summary)
    parser.add_argument("--autodl-image-root", default=os.path.join(AUTODL_DATASET_ROOT, "images"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = convert_eval(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
