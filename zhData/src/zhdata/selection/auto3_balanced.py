"""Build XML-free Auto3-balanced zhData training and format-calibration sets."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from statistics import mean
from typing import Any, Callable

from zhdata.data.identity import canonical_image_key, normalize_key
from zhdata.eval.exclusion import build_eval_excluder, excluder_summary, is_eval_excluded
from zhdata.selection.qa_selector import answer_quality, identity_key, normalize_dedup_text, safe_int
from zhdata.utils.io import ensure_parent, read_jsonl, write_json, write_text
from zhdata.utils.paths import LOCAL_DATASET_ROOT, LOCAL_OUTPUTS_ROOT

AUTO3_TASKS = ("recognition", "counting", "localization")
ALL_TASKS = ("recognition", "counting", "localization", "reasoning", "background")
HARD_SCENES = {"accident", "construction", "firesmoke", "jam", "weather"}
COUNT_BIN_QUOTAS = {"0": 0.30, "1": 0.20, "2-3": 0.25, "4+": 0.25}
RECOGNITION_BUCKET_QUOTAS = {
    "yes_positive": 0.30,
    "yes_negative": 0.30,
    "category_event": 0.25,
    "hard_scene": 0.15,
}
LOCALIZATION_BUCKET_QUOTAS = {
    "no_object": 0.15,
    "small": 0.40,
    "medium": 0.30,
    "large": 0.15,
}
TASK_QUOTAS = {
    "recognition": 0.24,
    "counting": 0.28,
    "localization": 0.28,
    "reasoning": 0.12,
    "background": 0.08,
}


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def task_of(record: Mapping[str, Any]) -> str:
    return str(record.get("task") or "unknown")


def answer_text(record: Mapping[str, Any]) -> str:
    return str(record.get("answer") or "").strip()


def question_text(record: Mapping[str, Any]) -> str:
    return str(record.get("question") or "").strip()


def image_key(record: Mapping[str, Any], dataset_root: str) -> str:
    return str(record.get("selected_image_key") or identity_key(record, dataset_root))


def image_key_for_raw(record: Mapping[str, Any], dataset_root: str) -> str:
    original_id = normalize_key(record.get("original_id"))
    if original_id:
        return f"original:{original_id}"
    root = os.path.join(dataset_root, "images")
    key = canonical_image_key(record.get("image_rel") or record.get("image"), image_root=root)
    return f"image:{key}" if key else ""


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
    if str(record.get("scene") or "") in HARD_SCENES:
        return "hard_scene"
    return "category_event"


def count_bin(record: Mapping[str, Any]) -> str:
    value = str(record.get("count_bin") or "unknown")
    if value in {"2", "3"}:
        return "2-3"
    return value


def localization_bucket(record: Mapping[str, Any]) -> str:
    if bool(record.get("no_object_answer")) or safe_int(record.get("bbox_count")) <= 0:
        return "no_object"
    size = str(record.get("bbox_size_bin") or "unknown").lower()
    if size in {"small", "tiny"}:
        return "small"
    if size == "medium":
        return "medium"
    if size == "large":
        return "large"
    return "small"


def bboxes(record: Mapping[str, Any]) -> list[list[float]]:
    value = record.get("bboxes")
    if isinstance(value, list):
        boxes = []
        for box in value:
            if isinstance(box, list) and len(box) >= 4:
                try:
                    boxes.append([float(box[0]), float(box[1]), float(box[2]), float(box[3])])
                except (TypeError, ValueError):
                    pass
        return boxes
    return []


def canonical_count_answer(record: Mapping[str, Any]) -> str:
    count = safe_int(record.get("gt_count"))
    return str(max(0, count))


def canonical_bbox_answer(record: Mapping[str, Any]) -> str:
    boxes = bboxes(record)
    if not boxes or bool(record.get("no_object_answer")):
        return "no"
    parts = []
    for box in boxes:
        coords = [int(round(float(v))) for v in box[:4]]
        parts.append(f"[{coords[0]}, {coords[1]}, {coords[2]}, {coords[3]}]")
    return "; ".join(parts)


def canonical_recognition_answer(record: Mapping[str, Any]) -> str:
    text = answer_text(record)
    if is_yes(record):
        return "yes"
    if is_no(record):
        return "no"
    return text.split(".")[0].strip()[:80] or text


def format_answer(record: Mapping[str, Any]) -> str:
    task = task_of(record)
    if task == "counting":
        return canonical_count_answer(record)
    if task == "localization":
        return canonical_bbox_answer(record)
    if task == "recognition":
        return canonical_recognition_answer(record)
    return answer_text(record)


def qa_score(record: Mapping[str, Any]) -> float:
    task = task_of(record)
    score = 0.30 * float(record.get("image_score") or 0.0)
    score += 0.20 * answer_quality(record)
    if task == "counting":
        score += 0.35 * {"0": 1.0, "1": 0.85, "2-3": 0.75, "4+": 0.80}.get(count_bin(record), 0.3)
    elif task == "localization":
        score += 0.25 * (1.0 if safe_int(record.get("bbox_count")) > 0 else 0.5)
        score += 0.10 * {"small": 1.0, "medium": 0.8, "large": 0.7}.get(str(record.get("bbox_size_bin") or ""), 0.4)
    elif task == "recognition":
        score += 0.30 * {"yes_negative": 1.0, "hard_scene": 0.9, "category_event": 0.8, "yes_positive": 0.75}.get(recognition_bucket(record), 0.5)
    else:
        score += 0.20
    return round(clamp01(score), 6)


def load_selected_images(path: str, dataset_root: str) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(path):
        item = dict(record)
        for key in [image_key_for_raw(item, dataset_root), f"original:{normalize_key(item.get('original_id'))}"]:
            if key:
                selected[key] = item
    return selected


def merge_image(record: Mapping[str, Any], image_record: Mapping[str, Any], dataset_root: str) -> dict[str, Any]:
    item = dict(record)
    item["image_score"] = float(image_record.get("image_score") or image_record.get("image_core_score") or 0.0)
    item["visual_typicality"] = float(image_record.get("visual_typicality") or 0.0)
    item["visual_cluster"] = image_record.get("visual_cluster")
    item["selected_image_key"] = image_key_for_raw(image_record, dataset_root)
    item["selected_original_id"] = image_record.get("original_id")
    item["selected_image_rel"] = image_record.get("image_rel")
    return item


def build_pool(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selected_images = load_selected_images(args.selected_images, args.dataset_root)
    eval_excluder = build_eval_excluder(args.exclude_jsonl or [], args.dataset_root)
    records: list[dict[str, Any]] = []
    selected_image_keys: set[str] = set()
    total = 0
    matched = 0
    eval_excluded = 0
    for record in read_jsonl(args.qa_input):
        total += 1
        if args.limit and total > args.limit:
            break
        if is_eval_excluded(record, eval_excluder, args.dataset_root):
            eval_excluded += 1
            continue
        key = image_key_for_raw(record, args.dataset_root)
        image_record = selected_images.get(key)
        if image_record is None and args.allow_carrier_images and task_of(record) == "counting" and count_bin(record) == "0":
            image_record = record
        if image_record is None:
            continue
        item = merge_image(record, image_record, args.dataset_root)
        item["qa_score_auto3"] = qa_score(item)
        records.append(item)
        matched += 1
        selected_image_keys.add(image_key(item, args.dataset_root))
    summary = {
        "total_qa_scanned": total,
        "pool_qa": len(records),
        "matched_selected_or_carrier": matched,
        "eval_excluded_qa": eval_excluded,
        "pool_unique_images": len(selected_image_keys),
        "eval_excluder": excluder_summary(eval_excluder),
    }
    return records, summary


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

    def can_take(
        self,
        record: Mapping[str, Any],
        *,
        max_qa_per_image: int | None = None,
        task_caps: Mapping[str, int] | None = None,
        bucket_caps: Mapping[str, int] | None = None,
    ) -> bool:
        record_id = str(record.get("id") or "")
        if record_id in self.ids:
            return False
        key = image_key(record, self.args.dataset_root)
        if self.image_counts[key] >= (max_qa_per_image or self.args.max_qa_per_image):
            return False
        task = task_of(record)
        if task_caps is not None and self.task_counts[task] >= task_caps.get(task, 0):
            return False
        bucket_key_value = bucket_key(record)
        if bucket_caps is not None and self.bucket_counts[bucket_key_value] >= bucket_caps.get(bucket_key_value, 0):
            return False
        if self.image_task_counts[(key, task)] >= self.args.max_same_task_per_image:
            return False
        pair = (key, normalize_dedup_text(record.get("question")), normalize_dedup_text(record.get("answer")))
        return pair not in self.pairs

    def take(
        self,
        record: Mapping[str, Any],
        *,
        max_qa_per_image: int | None = None,
        format_answer_override: bool = False,
        task_caps: Mapping[str, int] | None = None,
        bucket_caps: Mapping[str, int] | None = None,
    ) -> bool:
        if not self.can_take(record, max_qa_per_image=max_qa_per_image, task_caps=task_caps, bucket_caps=bucket_caps):
            return False
        item = dict(record)
        if format_answer_override:
            item["raw_answer"] = item.get("answer")
            item["answer"] = format_answer(item)
            item["answer_format_calibrated"] = True
        key = image_key(item, self.args.dataset_root)
        task = task_of(item)
        pair = (key, normalize_dedup_text(item.get("question")), normalize_dedup_text(item.get("answer")))
        self.selected.append(item)
        self.ids.add(str(item.get("id") or ""))
        self.pairs.add(pair)
        self.image_counts[key] += 1
        self.image_task_counts[(key, task)] += 1
        self.task_counts[task] += 1
        self.bucket_counts[bucket_key(item)] += 1
        return True


def bucket_key(record: Mapping[str, Any]) -> str:
    return f"{task_of(record)}|{bucket_of(record)}"


def bucket_of(record: Mapping[str, Any]) -> str:
    task = task_of(record)
    if task == "counting":
        return count_bin(record)
    if task == "localization":
        return localization_bucket(record)
    if task == "recognition":
        return recognition_bucket(record)
    return "other"


def sort_records(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return sorted((dict(r) for r in records), key=lambda item: float(item.get("qa_score_auto3") or 0.0), reverse=True)


def targets(total: int, quotas: Mapping[str, float]) -> dict[str, int]:
    result = {key: int(math.floor(total * value)) for key, value in quotas.items()}
    remainder = total - sum(result.values())
    for key in sorted(quotas, key=lambda item: quotas[item], reverse=True):
        if remainder <= 0:
            break
        result[key] += 1
        remainder -= 1
    return result


def fill_bucket(
    selector: Selector,
    records: Sequence[Mapping[str, Any]],
    target: int,
    predicate: Callable[[Mapping[str, Any]], bool],
    *,
    task_caps: Mapping[str, int],
    format_answer_override: bool = False,
) -> None:
    matched_key = None
    for record in records:
        if not predicate(record):
            continue
        if matched_key is None:
            matched_key = bucket_key(record)
        if selector.bucket_counts[matched_key] >= target:
            break
        selector.take(
            record,
            format_answer_override=format_answer_override,
            task_caps=task_caps,
            bucket_caps={matched_key: target},
        )


def fill_task_to_target(
    selector: Selector,
    records: Sequence[Mapping[str, Any]],
    task: str,
    target: int,
    *,
    format_answer_override: bool = False,
) -> None:
    for record in records:
        if selector.task_counts[task] >= target:
            break
        if task_of(record) != task:
            continue
        selector.take(record, format_answer_override=format_answer_override, task_caps={task: target})


def fill_task_with_bucket_caps(
    selector: Selector,
    records: Sequence[Mapping[str, Any]],
    task: str,
    target: int,
    bucket_targets: Mapping[str, int],
    *,
    format_answer_override: bool = False,
) -> None:
    caps = {f"{task}|{bucket}": count for bucket, count in bucket_targets.items()}
    for record in records:
        if selector.task_counts[task] >= target:
            break
        if task_of(record) != task:
            continue
        selector.take(
            record,
            format_answer_override=format_answer_override,
            task_caps={task: target},
            bucket_caps=caps,
        )


def fill_global_with_caps(
    selector: Selector,
    records: Sequence[Mapping[str, Any]],
    total_target: int,
    task_targets: Mapping[str, int],
    auto3_bucket_targets: Mapping[str, Mapping[str, int]],
    *,
    format_mode: bool = False,
) -> None:
    bucket_caps: dict[str, int] = {}
    for task, buckets in auto3_bucket_targets.items():
        bucket_caps.update({f"{task}|{bucket}": count for bucket, count in buckets.items()})
    for record in records:
        if len(selector.selected) >= total_target:
            break
        task = task_of(record)
        if format_mode and task not in AUTO3_TASKS:
            continue
        if task in AUTO3_TASKS:
            selector.take(
                record,
                format_answer_override=format_mode,
                task_caps=task_targets,
                bucket_caps=bucket_caps,
            )
        else:
            selector.take(record, task_caps=task_targets)


def fill_global_overflow(
    selector: Selector,
    records: Sequence[Mapping[str, Any]],
    total_target: int,
    *,
    format_mode: bool = False,
) -> None:
    for record in records:
        if len(selector.selected) >= total_target:
            break
        if format_mode and task_of(record) not in AUTO3_TASKS:
            continue
        selector.take(record, format_answer_override=format_mode)


def select_balanced(records: Sequence[Mapping[str, Any]], args: argparse.Namespace, *, format_mode: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selector = Selector(args)
    total_target = min(args.target_qa, len(records))
    task_targets = targets(total_target, TASK_QUOTAS if not format_mode else {"recognition": 0.30, "counting": 0.35, "localization": 0.35})
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in sort_records(records):
        by_task[task_of(record)].append(record)

    rec_target = task_targets.get("recognition", 0)
    rec_targets = targets(rec_target, RECOGNITION_BUCKET_QUOTAS)
    rec = by_task.get("recognition", [])
    cnt_target = task_targets.get("counting", 0)
    cnt_targets = targets(cnt_target, COUNT_BIN_QUOTAS)
    cnt = by_task.get("counting", [])
    loc_target = task_targets.get("localization", 0)
    loc_targets = targets(loc_target, LOCALIZATION_BUCKET_QUOTAS)
    loc = by_task.get("localization", [])
    bucket_plan = [
        ("localization", loc, loc_targets, localization_bucket),
        ("counting", cnt, cnt_targets, count_bin),
        ("recognition", rec, rec_targets, recognition_bucket),
    ] if format_mode else [
        ("recognition", rec, rec_targets, recognition_bucket),
        ("counting", cnt, cnt_targets, count_bin),
        ("localization", loc, loc_targets, localization_bucket),
    ]
    for task, task_records, task_bucket_targets, bucket_fn in bucket_plan:
        for bucket, target in task_bucket_targets.items():
            fill_bucket(
                selector,
                task_records,
                target,
                lambda r, t=task, b=bucket, fn=bucket_fn: task_of(r) == t and fn(r) == b,
                task_caps=task_targets,
                format_answer_override=format_mode,
            )

    if not format_mode:
        for task in ("reasoning", "background"):
            fill_task_to_target(selector, by_task.get(task, []), task, task_targets.get(task, 0))

    fill_task_with_bucket_caps(selector, rec, "recognition", rec_target, rec_targets, format_answer_override=format_mode)
    fill_task_with_bucket_caps(selector, cnt, "counting", cnt_target, cnt_targets, format_answer_override=format_mode)
    fill_task_with_bucket_caps(selector, loc, "localization", loc_target, loc_targets, format_answer_override=format_mode)

    fill_global_with_caps(
        selector,
        sort_records(records),
        total_target,
        task_targets,
        {"recognition": rec_targets, "counting": cnt_targets, "localization": loc_targets},
        format_mode=format_mode,
    )

    before_global_fallback = len(selector.selected)
    if args.allow_quota_overflow:
        fill_global_overflow(selector, sort_records(records), total_target, format_mode=format_mode)

    extra = {
        "fallback_overflow_qa": len(selector.selected) - before_global_fallback,
        "task_shortages": {
            task: max(0, target - selector.task_counts.get(task, 0))
            for task, target in task_targets.items()
            if not (format_mode and task not in AUTO3_TASKS)
        },
        "bucket_targets": {
            "recognition": rec_targets,
            "counting": cnt_targets,
            "localization": loc_targets,
        },
    }
    return selector.selected, summarize(records, selector.selected, selector, args, task_targets, format_mode, extra)


def to_sharegpt(records: Sequence[Mapping[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[image_key(record, args.dataset_root)].append(record)
    data = []
    order = {"recognition": 0, "counting": 1, "localization": 2, "reasoning": 3, "background": 4}
    for key, group in grouped.items():
        group = sorted(group, key=lambda r: (order.get(task_of(r), 9), -float(r.get("qa_score_auto3") or 0.0)))
        image_rel = str(group[0].get("image_rel") or group[0].get("selected_image_rel") or "")
        image_path = os.path.join(args.autodl_image_root, image_rel).replace("\\", "/")
        conversations = []
        for record in group:
            conversations.append({"from": "human", "value": question_text(record)})
            conversations.append({"from": "gpt", "value": answer_text(record)})
        data.append({
            "id": key,
            "image": image_path,
            "conversations": conversations,
            "meta": {
                "method": args.method_name,
                "image_rel": image_rel,
                "qa_ids": [record.get("id") for record in group],
                "task_counts": dict(sorted(Counter(task_of(r) for r in group).items())),
            },
        })
    return data


def write_jsonl(records: Sequence[Mapping[str, Any]], path: str) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_sharegpt(records: Sequence[Mapping[str, Any]], args: argparse.Namespace) -> None:
    ensure_parent(args.sharegpt_output)
    with open(args.sharegpt_output, "w", encoding="utf-8") as handle:
        json.dump(to_sharegpt(records, args), handle, ensure_ascii=False, indent=2)


def describe(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0}
    ordered = sorted(values)

    def q(ratio: float) -> float:
        if len(ordered) == 1:
            return float(ordered[0])
        pos = (len(ordered) - 1) * ratio
        low = math.floor(pos)
        high = math.ceil(pos)
        if low == high:
            return float(ordered[low])
        weight = pos - low
        return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)

    return {"min": min(values), "mean": mean(values), "p50": q(0.5), "p90": q(0.9), "p95": q(0.95), "max": max(values)}


def summarize(
    records: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
    selector: Selector,
    args: argparse.Namespace,
    task_targets: Mapping[str, int],
    format_mode: bool,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    rec = [r for r in selected if task_of(r) == "recognition"]
    cnt = [r for r in selected if task_of(r) == "counting"]
    loc = [r for r in selected if task_of(r) == "localization"]
    bbox_positive = sum(1 for r in loc if safe_int(r.get("bbox_count")) > 0)
    no_object = sum(1 for r in loc if localization_bucket(r) == "no_object")
    summary = {
        "method": args.method_name,
        "format_mode": format_mode,
        "qa_input": args.qa_input,
        "selected_images": args.selected_images,
        "output": args.output,
        "sharegpt_output": args.sharegpt_output,
        "target_qa": args.target_qa,
        "pool_qa": len(records),
        "selected_qa": len(selected),
        "selected_images_used": len(selector.image_counts),
        "max_qa_per_image": args.max_qa_per_image,
        "actual_max_qa_per_image": max(selector.image_counts.values()) if selector.image_counts else 0,
        "max_same_task_per_image": args.max_same_task_per_image,
        "actual_max_same_task_per_image": max(selector.image_task_counts.values()) if selector.image_task_counts else 0,
        "task_targets": dict(task_targets),
        "task_shortages": dict((extra or {}).get("task_shortages", {})),
        "fallback_overflow_qa": int((extra or {}).get("fallback_overflow_qa", 0)),
        "bucket_targets": dict((extra or {}).get("bucket_targets", {})),
        "bucket_counts": dict(sorted(selector.bucket_counts.items())),
        "task_counts": dict(sorted(Counter(task_of(r) for r in selected).items())),
        "scene_counts": dict(sorted(Counter(str(r.get("scene") or "unknown") for r in selected).items())),
        "counting": {
            "total": len(cnt),
            "count_bin_counts": dict(sorted(Counter(count_bin(r) for r in cnt).items())),
        },
        "recognition": {
            "total": len(rec),
            "bucket_counts": dict(sorted(Counter(recognition_bucket(r) for r in rec).items())),
        },
        "localization": {
            "total": len(loc),
            "bbox_positive": bbox_positive,
            "bbox_positive_ratio": bbox_positive / len(loc) if loc else 0.0,
            "no_object": no_object,
            "no_object_ratio": no_object / len(loc) if loc else 0.0,
            "bbox_size_counts": dict(sorted(Counter(str(r.get("bbox_size_bin") or "unknown") for r in loc).items())),
            "parseable_bbox_answers": sum(1 for r in loc if bboxes(r)),
        },
        "qa_score_auto3": describe([float(r.get("qa_score_auto3") or 0.0) for r in selected]),
    }
    if hasattr(args, "_pool_summary"):
        summary["pool_summary"] = args._pool_summary
    return summary


def write_summary_md(summary: Mapping[str, Any], path: str) -> None:
    lines = [
        "# zhData-Core-Auto3 Summary",
        "",
        f"- Method: {summary['method']}",
        f"- Format mode: {summary['format_mode']}",
        f"- Output: {summary['output']}",
        f"- ShareGPT: {summary['sharegpt_output']}",
        f"- Pool QA: {summary['pool_qa']}",
        f"- Selected QA: {summary['selected_qa']}",
        f"- Selected images used: {summary['selected_images_used']}",
        f"- Max QA/image: {summary['actual_max_qa_per_image']}",
        f"- Fallback overflow QA: {summary.get('fallback_overflow_qa', 0)}",
        "",
        "## Task Counts",
        "",
        "| Task | Target | Count | Shortage |",
        "|---|---:|---:|---:|",
    ]
    for task, target in summary.get("task_targets", {}).items():
        lines.append(
            f"| {task} | {target} | {summary.get('task_counts', {}).get(task, 0)} | "
            f"{summary.get('task_shortages', {}).get(task, 0)} |"
        )
    lines.extend([
        "",
        "## Counting",
        "",
        "| count_bin | Count |",
        "|---|---:|",
    ])
    for key, value in summary.get("counting", {}).get("count_bin_counts", {}).items():
        lines.append(f"| {key} | {value} |")
    lines.extend([
        "",
        "## Recognition",
        "",
        "| Bucket | Count |",
        "|---|---:|",
    ])
    for key, value in summary.get("recognition", {}).get("bucket_counts", {}).items():
        lines.append(f"| {key} | {value} |")
    lines.extend([
        "",
        "## Localization",
        "",
        f"- BBox positive ratio: {summary.get('localization', {}).get('bbox_positive_ratio', 0.0):.4f}",
        f"- No-object ratio: {summary.get('localization', {}).get('no_object_ratio', 0.0):.4f}",
    ])
    write_text(lines, path)


def build_dataset(args: argparse.Namespace) -> dict[str, Any]:
    records, pool_summary = build_pool(args)
    args._pool_summary = pool_summary
    selected, summary = select_balanced(records, args, format_mode=args.format_mode)
    write_jsonl(selected, args.output)
    write_sharegpt(selected, args)
    write_json(summary, args.summary_json)
    write_summary_md(summary, args.summary_md)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    root = LOCAL_OUTPUTS_ROOT
    parser = argparse.ArgumentParser(description="Build XML-free zhData-Core-Auto3 balanced datasets.")
    parser.add_argument("--qa-input", default=os.path.join(root, "evidence", "mits_evidence_qa.jsonl"))
    parser.add_argument("--selected-images", default=os.path.join(root, "selection", "images", "selected_images_15pct.jsonl"))
    parser.add_argument("--dataset-root", default=LOCAL_DATASET_ROOT)
    parser.add_argument("--autodl-image-root", default="/root/autodl-tmp/data/dataset/images")
    parser.add_argument("--name", default="zhdata-core15-auto3-balanced-train16")
    parser.add_argument("--output", default=None)
    parser.add_argument("--sharegpt-output", default=None)
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--summary-md", default=None)
    parser.add_argument("--target-qa", type=int, default=300000)
    parser.add_argument("--max-qa-per-image", type=int, default=16)
    parser.add_argument("--max-same-task-per-image", type=int, default=6)
    parser.add_argument("--allow-carrier-images", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--allow-quota-overflow", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--format-mode", action="store_true")
    parser.add_argument("--exclude-jsonl", action="append", default=[os.path.join(root, "eval", "eval-balanced-1750.jsonl"), os.path.join(root, "eval", "eval-balanced-easy-1750.jsonl")])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    if args.format_mode and args.name == "zhdata-core15-auto3-balanced-train16":
        args.name = "zhdata-core-auto3-format-80k"
        args.target_qa = 80000 if args.target_qa == 300000 else args.target_qa
        args.max_qa_per_image = 4 if args.max_qa_per_image == 16 else args.max_qa_per_image
        args.max_same_task_per_image = 3 if args.max_same_task_per_image == 6 else args.max_same_task_per_image
    args.method_name = "zhData-Core-Auto3-Format" if args.format_mode else "zhData-Core-Auto3-Balanced"
    if args.output is None:
        args.output = os.path.join(root, "selection", "qa", f"{args.name}.jsonl")
    if args.sharegpt_output is None:
        args.sharegpt_output = os.path.join(root, "selection", "qa", f"{args.name}_sharegpt_autodl.json")
    if args.summary_json is None:
        args.summary_json = os.path.join(root, "selection", "summaries", f"{args.name}_summary.json")
    if args.summary_md is None:
        args.summary_md = os.path.join(root, "selection", "summaries", f"{args.name}_summary.md")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = build_dataset(args)
    print(json.dumps({
        "method": summary["method"],
        "selected_qa": summary["selected_qa"],
        "selected_images_used": summary["selected_images_used"],
        "output": summary["output"],
        "sharegpt_output": summary["sharegpt_output"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
