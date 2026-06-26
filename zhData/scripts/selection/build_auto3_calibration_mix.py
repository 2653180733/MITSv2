#!/usr/bin/env python
"""Build a task-balanced Auto3 calibration mix for post-training.

This dataset is intended for a short SFT stage after the PreSel-Core15
MITS-style epoch. It keeps recognition/counting active while emphasizing
positive localization, especially small boxes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhdata.eval.exclusion import build_eval_excluder, is_eval_excluded
from zhdata.utils.io import ensure_parent, read_jsonl, write_json, write_text


TASK_QUOTAS = {"localization": 0.50, "counting": 0.25, "recognition": 0.25}
COUNT_QUOTAS = {"0": 0.25, "1": 0.25, "2-3": 0.25, "4+": 0.25}
RECOGNITION_QUOTAS = {"yes_positive": 0.35, "yes_negative": 0.35, "category_event": 0.30}
LOCALIZATION_QUOTAS = {"small": 0.55, "medium": 0.28, "large": 0.17, "no_object": 0.15}
HARD_SCENES = {"accident", "construction", "firesmoke", "jam", "weather"}
CAPTION_QUESTION = "Describe the traffic scene in the image."


def norm_key(value: Any) -> str:
    return str(value or "").replace("\\", "/").strip().removesuffix(".jpg").removesuffix(".png")


def record_key(record: Mapping[str, Any]) -> str:
    return norm_key(record.get("original_id") or record.get("image_rel") or record.get("selected_image_key"))


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def task_of(record: Mapping[str, Any]) -> str:
    return str(record.get("task") or "")


def count_bin(record: Mapping[str, Any]) -> str:
    value = str(record.get("count_bin") or "unknown")
    return "2-3" if value in {"2", "3"} else value


def answer_text(record: Mapping[str, Any]) -> str:
    return str(record.get("answer") or "").strip()


def question_text(record: Mapping[str, Any]) -> str:
    return str(record.get("question") or "").strip()


def is_yes(record: Mapping[str, Any]) -> bool:
    return answer_text(record).lower().startswith(("yes", "yeah", "true"))


def is_no(record: Mapping[str, Any]) -> bool:
    text = answer_text(record).lower()
    return text.startswith(("no", "nope", "false")) or bool(record.get("no_object_answer"))


def recognition_bucket(record: Mapping[str, Any]) -> str:
    if is_no(record):
        return "yes_negative"
    if is_yes(record):
        return "yes_positive"
    return "category_event"


def localization_bucket(record: Mapping[str, Any]) -> str:
    if bool(record.get("no_object_answer")) or safe_int(record.get("bbox_count")) <= 0:
        return "no_object"
    size = str(record.get("bbox_size_bin") or "small").lower()
    if size in {"tiny", "small"}:
        return "small"
    if size == "medium":
        return "medium"
    if size == "large":
        return "large"
    return "small"


def bucket_of(record: Mapping[str, Any]) -> str:
    task = task_of(record)
    if task == "counting":
        return count_bin(record)
    if task == "recognition":
        return recognition_bucket(record)
    if task == "localization":
        return localization_bucket(record)
    return "other"


def parse_bboxes(value: Any) -> list[list[float]]:
    if isinstance(value, list):
        boxes = []
        for item in value:
            if isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) >= 4:
                try:
                    boxes.append([float(item[0]), float(item[1]), float(item[2]), float(item[3])])
                except (TypeError, ValueError):
                    pass
        return boxes
    text = str(value or "")
    boxes = []
    pattern = re.compile(
        r"[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*"
        r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]"
    )
    for match in pattern.finditer(text):
        boxes.append([float(match.group(i)) for i in range(1, 5)])
    return boxes


def image_abs_path(dataset_root: str, image_rel: str) -> str:
    rel = str(image_rel or "").replace("\\", "/")
    if os.path.isabs(rel):
        return rel
    if rel.startswith("images/"):
        rel = rel[len("images/") :]
    return os.path.join(dataset_root, "images", rel)


def image_size(dataset_root: str, image_rel: str) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(image_abs_path(dataset_root, image_rel)) as image:
            return int(image.width), int(image.height)
    except Exception:
        return 1920, 1080


def abs_bbox_answer(record: Mapping[str, Any], width: int, height: int) -> str:
    boxes = parse_bboxes(record.get("bboxes") or record.get("answer"))
    if not boxes or bool(record.get("no_object_answer")):
        return "no"
    parts = []
    for box in boxes:
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        left, right = sorted([x1, x2])
        top, bottom = sorted([y1, y2])
        if max(abs(left), abs(top), abs(right), abs(bottom)) <= 1.5:
            left, right = left * width, right * width
            top, bottom = top * height, bottom * height
        parts.append(f"[{round(left)}, {round(top)}, {round(right)}, {round(bottom)}]")
    return "; ".join(parts)


def calibrated_answer(record: Mapping[str, Any], width: int, height: int) -> str:
    task = task_of(record)
    if task == "counting":
        return str(max(0, safe_int(record.get("gt_count"))))
    if task == "recognition":
        if is_yes(record):
            return "yes"
        if is_no(record):
            return "no"
        return answer_text(record).split(".")[0].strip()[:80] or answer_text(record)
    if task == "localization":
        return abs_bbox_answer(record, width, height)
    return answer_text(record)


def load_selected_keys(path: str) -> set[str]:
    keys = set()
    for record in read_jsonl(path):
        key = record_key(record)
        if key:
            keys.add(key)
    return keys


def score_record(record: Mapping[str, Any]) -> tuple[int, int, str]:
    task = task_of(record)
    scene_bonus = 1 if str(record.get("scene") or "") in HARD_SCENES else 0
    if task == "localization":
        positive = 1 if localization_bucket(record) != "no_object" else 0
        small = 1 if localization_bucket(record) == "small" else 0
        return (positive, small, scene_bonus)
    if task == "counting":
        priority = {"0": 4, "1": 3, "2-3": 2, "4+": 2}.get(count_bin(record), 0)
        return (priority, scene_bonus, safe_int(record.get("gt_count")))
    if task == "recognition":
        bucket_priority = {"yes_negative": 3, "category_event": 2, "yes_positive": 1}.get(recognition_bucket(record), 0)
        return (bucket_priority, scene_bonus, 0)
    return (0, 0, 0)


class Selector:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.selected: list[dict[str, Any]] = []
        self.ids: set[str] = set()
        self.pairs: set[tuple[str, str, str]] = set()
        self.image_counts: Counter[str] = Counter()
        self.image_task_counts: Counter[tuple[str, str]] = Counter()
        self.task_counts: Counter[str] = Counter()
        self.bucket_counts: Counter[str] = Counter()

    def take(self, record: Mapping[str, Any], task_target: int | None = None, bucket_target: int | None = None) -> bool:
        rid = str(record.get("id") or "")
        if rid in self.ids:
            return False
        key = record_key(record)
        task = task_of(record)
        bucket = bucket_of(record)
        if task_target is not None and self.task_counts[task] >= task_target:
            return False
        if bucket_target is not None and self.bucket_counts[f"{task}|{bucket}"] >= bucket_target:
            return False
        if self.image_counts[key] >= self.args.max_qa_per_image:
            return False
        if self.image_task_counts[(key, task)] >= self.args.max_same_task_per_image:
            return False
        pair = (key, question_text(record).lower(), answer_text(record).lower())
        if pair in self.pairs:
            return False
        item = dict(record)
        width, height = image_size(self.args.dataset_root, str(item.get("image_rel") or ""))
        item["raw_answer"] = item.get("answer")
        item["answer"] = calibrated_answer(item, width, height)
        item["answer_format_calibrated"] = True
        item["image_width"] = width
        item["image_height"] = height
        item["calibration_bucket"] = bucket
        item["calibration_method"] = "presel-core15-auto3-calibration-mix"
        self.selected.append(item)
        self.ids.add(rid)
        self.pairs.add(pair)
        self.image_counts[key] += 1
        self.image_task_counts[(key, task)] += 1
        self.task_counts[task] += 1
        self.bucket_counts[f"{task}|{bucket}"] += 1
        return True


def allocate(total: int, quotas: Mapping[str, float]) -> dict[str, int]:
    targets = {key: int(total * value) for key, value in quotas.items()}
    missing = total - sum(targets.values())
    for key in sorted(quotas, key=lambda item: quotas[item], reverse=True):
        if missing <= 0:
            break
        targets[key] += 1
        missing -= 1
    return targets


def valid_record(record: Mapping[str, Any]) -> bool:
    return task_of(record) in TASK_QUOTAS and bool(question_text(record)) and bool(answer_text(record))


def build(args: argparse.Namespace) -> dict[str, Any]:
    selected_keys = load_selected_keys(args.selected_images)
    excluder = build_eval_excluder(args.exclude_jsonl or [], args.dataset_root)
    by_task_bucket: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    scanned = matched = excluded = 0
    for record in read_jsonl(args.qa_input):
        scanned += 1
        if not valid_record(record):
            continue
        if record_key(record) not in selected_keys:
            continue
        if is_eval_excluded(record, excluder, args.dataset_root):
            excluded += 1
            continue
        matched += 1
        by_task_bucket[(task_of(record), bucket_of(record))].append(dict(record))
    for records in by_task_bucket.values():
        records.sort(key=score_record, reverse=True)

    selector = Selector(args)
    task_targets = allocate(args.target_qa, TASK_QUOTAS)
    bucket_targets = {
        "localization": allocate(task_targets["localization"], LOCALIZATION_QUOTAS),
        "counting": allocate(task_targets["counting"], COUNT_QUOTAS),
        "recognition": allocate(task_targets["recognition"], RECOGNITION_QUOTAS),
    }
    for task in ["localization", "counting", "recognition"]:
        for bucket, target in bucket_targets[task].items():
            for record in by_task_bucket.get((task, bucket), []):
                if selector.bucket_counts[f"{task}|{bucket}"] >= target:
                    break
                selector.take(record, task_target=task_targets[task], bucket_target=target)
    for task in ["localization", "counting", "recognition"]:
        candidates = []
        for (candidate_task, _bucket), records in by_task_bucket.items():
            if candidate_task == task:
                candidates.extend(records)
        candidates.sort(key=score_record, reverse=True)
        for record in candidates:
            if selector.task_counts[task] >= task_targets[task]:
                break
            selector.take(record, task_target=task_targets[task])

    write_outputs(selector.selected, args)
    return summarize(selector, args, scanned, matched, excluded, task_targets, bucket_targets, by_task_bucket)


def write_outputs(records: Sequence[Mapping[str, Any]], args: argparse.Namespace) -> None:
    ensure_parent(args.output)
    with open(args.output, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record_key(record)].append(record)
    data = []
    order = {"recognition": 0, "counting": 1, "localization": 2}
    for key, group in grouped.items():
        group = sorted(group, key=lambda item: (order.get(task_of(item), 9), str(item.get("id") or "")))
        image_rel = str(group[0].get("image_rel") or "")
        conversations = []
        for record in group:
            conversations.append({"from": "human", "value": question_text(record)})
            conversations.append({"from": "gpt", "value": answer_text(record)})
        data.append({
            "id": key.replace("/", "_").replace(":", "_"),
            "image": os.path.join(args.autodl_image_root, image_rel).replace("\\", "/"),
            "conversations": conversations,
            "meta": {
                "method": "presel-core15-auto3-calibration-mix",
                "image_rel": image_rel,
                "qa_ids": [record.get("id") for record in group],
                "task_counts": dict(sorted(Counter(task_of(record) for record in group).items())),
                "bucket_counts": dict(sorted(Counter(f"{task_of(record)}|{bucket_of(record)}" for record in group).items())),
            },
        })
    ensure_parent(args.sharegpt_output)
    with open(args.sharegpt_output, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def summarize(
    selector: Selector,
    args: argparse.Namespace,
    scanned: int,
    matched: int,
    excluded: int,
    task_targets: Mapping[str, int],
    bucket_targets: Mapping[str, Mapping[str, int]],
    pool: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    selected = selector.selected
    summary = {
        "method": "presel-core15-auto3-calibration-mix",
        "qa_input": args.qa_input,
        "selected_images": args.selected_images,
        "output": args.output,
        "sharegpt_output": args.sharegpt_output,
        "target_qa": args.target_qa,
        "selected_qa": len(selected),
        "selected_images_used": len(selector.image_counts),
        "scanned_qa": scanned,
        "matched_core15_auto3_qa": matched,
        "eval_excluded_qa": excluded,
        "max_qa_per_image": args.max_qa_per_image,
        "actual_max_qa_per_image": max(selector.image_counts.values()) if selector.image_counts else 0,
        "max_same_task_per_image": args.max_same_task_per_image,
        "actual_max_same_task_per_image": max(selector.image_task_counts.values()) if selector.image_task_counts else 0,
        "task_targets": dict(task_targets),
        "task_counts": dict(sorted(selector.task_counts.items())),
        "bucket_targets": {task: dict(values) for task, values in bucket_targets.items()},
        "bucket_counts": dict(sorted(selector.bucket_counts.items())),
        "pool_bucket_counts": {f"{task}|{bucket}": len(records) for (task, bucket), records in sorted(pool.items())},
        "scene_counts": dict(sorted(Counter(str(record.get("scene") or "unknown") for record in selected).items())),
    }
    write_json(summary, args.summary_json)
    lines = [
        "# PreSel-Core15 Auto3 Calibration Mix Summary",
        "",
        f"- Selected QA: {summary['selected_qa']}",
        f"- Selected images used: {summary['selected_images_used']}",
        f"- ShareGPT: {summary['sharegpt_output']}",
        f"- Max QA/image: {summary['actual_max_qa_per_image']}",
        "",
        "## Task Counts",
        "",
        "| Task | Target | Count |",
        "|---|---:|---:|",
    ]
    for task, target in task_targets.items():
        lines.append(f"| {task} | {target} | {summary['task_counts'].get(task, 0)} |")
    lines.extend(["", "## Bucket Counts", "", "| Bucket | Target | Count |", "|---|---:|---:|"])
    for task, targets in bucket_targets.items():
        for bucket, target in targets.items():
            key = f"{task}|{bucket}"
            lines.append(f"| {key} | {target} | {summary['bucket_counts'].get(key, 0)} |")
    write_text(lines, args.summary_md)
    return summary


def parse_args() -> argparse.Namespace:
    root = Path(r"D:\Code\PyCode\MITS\MITSv2\zhData_outputs")
    parser = argparse.ArgumentParser(description="Build PreSel-Core15 Auto3 calibration mix.")
    parser.add_argument("--qa-input", default=str(root / "evidence" / "mits_evidence_qa.jsonl"))
    parser.add_argument("--selected-images", default=str(root / "selection" / "images" / "selected_images_presel_traffic_core15.jsonl"))
    parser.add_argument("--dataset-root", default=r"D:\Code\PyCode\multi_traffic\src\data\archives\dataset")
    parser.add_argument("--autodl-image-root", default="/root/autodl-tmp/data/dataset/images")
    parser.add_argument("--output", default=str(root / "selection" / "qa" / "zhdata-presel-core15-auto3-calibration-mix-30k.jsonl"))
    parser.add_argument("--sharegpt-output", default=str(root / "selection" / "qa" / "zhdata-presel-core15-auto3-calibration-mix-30k_sharegpt_autodl.json"))
    parser.add_argument("--summary-json", default=str(root / "selection" / "summaries" / "zhdata-presel-core15-auto3-calibration-mix-30k_summary.json"))
    parser.add_argument("--summary-md", default=str(root / "selection" / "summaries" / "zhdata-presel-core15-auto3-calibration-mix-30k_summary.md"))
    parser.add_argument("--target-qa", type=int, default=30000)
    parser.add_argument("--max-qa-per-image", type=int, default=4)
    parser.add_argument("--max-same-task-per-image", type=int, default=3)
    parser.add_argument("--exclude-jsonl", action="append", default=[str(root / "eval" / "eval-balanced-1750.jsonl"), str(root / "eval" / "eval-balanced-easy-1750.jsonl")])
    return parser.parse_args()


def main() -> None:
    summary = build(parse_args())
    print(json.dumps({
        "selected_qa": summary["selected_qa"],
        "selected_images_used": summary["selected_images_used"],
        "task_counts": summary["task_counts"],
        "sharegpt_output": summary["sharegpt_output"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
