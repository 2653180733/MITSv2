"""Auto3-aware refinement data construction for zhData-v2.

This module builds a compact recognition/counting/localization refinement set
from the already eval-clean selected-image QA pool.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from statistics import mean
from typing import Any

from zhdata.selection.qa_selector import (
    answer_quality,
    clamp01,
    count_difficulty,
    identity_key,
    normalize_dedup_text,
    safe_int,
)
from zhdata.utils.io import ensure_parent, read_jsonl, write_json, write_text
from zhdata.utils.paths import LOCAL_DATASET_ROOT, LOCAL_OUTPUTS_ROOT, image_abs_path

AUTO3_TASKS = ("localization", "counting", "recognition")
TASK_QUOTAS = {
    "localization": 0.45,
    "counting": 0.30,
    "recognition": 0.25,
}
TASK_ORDER = {
    "recognition": 0,
    "counting": 1,
    "localization": 2,
}
HARD_SCENES = {"accident", "construction", "firesmoke", "jam"}
TRAFFIC_TERMS = {
    "accident",
    "bike",
    "bus",
    "car",
    "collision",
    "construction",
    "diversion_sign",
    "fire",
    "firesmoke",
    "fog",
    "jam",
    "motorcycle",
    "person",
    "rain",
    "smoke",
    "snow",
    "spill",
    "traffic_cone",
    "truck",
    "vehicle",
    "weather",
    "wreck",
}
SMALL_BBOX_BINS = {"tiny", "small"}


def image_group_key(record: Mapping[str, Any], dataset_root: str) -> str:
    return str(record.get("selected_image_key") or identity_key(record, dataset_root))


def task_of(record: Mapping[str, Any]) -> str:
    return str(record.get("task") or "unknown")


def is_positive_bbox(record: Mapping[str, Any]) -> bool:
    return task_of(record) == "localization" and safe_int(record.get("bbox_count")) > 0


def is_no_object(record: Mapping[str, Any]) -> bool:
    return bool(record.get("no_object_answer")) or safe_int(record.get("gt_count")) == 0 and safe_int(record.get("bbox_count")) == 0


def is_small_bbox(record: Mapping[str, Any]) -> bool:
    return str(record.get("bbox_size_bin") or "").lower() in SMALL_BBOX_BINS


def is_multi_bbox(record: Mapping[str, Any]) -> bool:
    return safe_int(record.get("bbox_count")) >= 2


def is_hard_count(record: Mapping[str, Any]) -> bool:
    return str(record.get("count_bin") or "") in {"2-3", "4+"}


def is_recognition_positive(record: Mapping[str, Any]) -> bool:
    if task_of(record) != "recognition":
        return False
    answer = str(record.get("answer") or "").lower()
    return (
        not is_no_object(record)
        and ("yes" in answer or "there is" in answer or "there are" in answer or bool(record.get("has_positive_label")))
    )


def traffic_label_score(record: Mapping[str, Any]) -> float:
    labels = {str(item).lower() for item in (record.get("positive_labels") or [])}
    objects = {str(item).lower() for item in (record.get("object_classes") or [])}
    hits = (labels | objects) & TRAFFIC_TERMS
    return clamp01(len(hits) / 4.0)


def qa_value(record: Mapping[str, Any], image_score_v2: float) -> tuple[float, dict[str, float]]:
    task = task_of(record)
    positive = 1.0 if not is_no_object(record) else 0.0
    bbox_positive = 1.0 if is_positive_bbox(record) else 0.0
    hard_count = 1.0 if is_hard_count(record) else 0.0
    small_bbox = 1.0 if is_small_bbox(record) else 0.0
    multi_bbox = 1.0 if is_multi_bbox(record) else 0.0
    traffic = traffic_label_score(record)
    quality = answer_quality(record)

    if task == "localization":
        task_specific = clamp01(0.55 * bbox_positive + 0.20 * small_bbox + 0.15 * multi_bbox + 0.10 * traffic)
    elif task == "counting":
        task_specific = clamp01(0.50 * hard_count + 0.25 * positive + 0.15 * traffic + 0.10 * (1.0 if str(record.get("scene")) in HARD_SCENES else 0.0))
    elif task == "recognition":
        task_specific = clamp01(0.50 * (1.0 if is_recognition_positive(record) else positive) + 0.30 * traffic + 0.20 * quality)
    else:
        task_specific = 0.0

    components = {
        "image_score_v2": clamp01(image_score_v2),
        "task_specific": task_specific,
        "answer_quality": quality,
        "traffic_label": traffic,
        "positive": positive,
    }
    score = 0.35 * components["image_score_v2"] + 0.45 * task_specific + 0.15 * quality + 0.05 * traffic
    return round(clamp01(score), 6), components


def ratio(numerator: int, denominator: int) -> float:
    return 0.0 if denominator <= 0 else numerator / denominator


def image_stats(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    task_counts: Counter[str] = Counter(task_of(record) for record in records)
    loc_records = [record for record in records if task_of(record) == "localization"]
    count_records = [record for record in records if task_of(record) == "counting"]
    rec_records = [record for record in records if task_of(record) == "recognition"]
    loc_positive = sum(1 for record in loc_records if is_positive_bbox(record))
    loc_no_object = sum(1 for record in loc_records if is_no_object(record))
    loc_small = sum(1 for record in loc_records if is_small_bbox(record))
    loc_multi = sum(1 for record in loc_records if is_multi_bbox(record))
    hard_count = sum(1 for record in count_records if is_hard_count(record))
    rec_positive = sum(1 for record in rec_records if is_recognition_positive(record))

    task_coverage = sum(1 for task in AUTO3_TASKS if task_counts.get(task, 0) > 0) / len(AUTO3_TASKS)
    localization_value = clamp01(0.55 * ratio(loc_positive, len(loc_records)) + 0.25 * ratio(loc_small, len(loc_records)) + 0.20 * ratio(loc_multi, len(loc_records)))
    counting_value = clamp01(0.70 * ratio(hard_count, len(count_records)) + 0.30 * (1.0 if count_records else 0.0))
    recognition_value = clamp01(0.75 * ratio(rec_positive, len(rec_records)) + 0.25 * (1.0 if rec_records else 0.0))
    auto3_grounding = clamp01(0.45 * localization_value + 0.30 * counting_value + 0.20 * recognition_value + 0.05 * task_coverage)

    first = records[0]
    scene_balance = 1.0 if str(first.get("scene") or "") in HARD_SCENES else 0.65
    visual_typicality = clamp01(float(first.get("visual_typicality") or 0.0))
    image_score_v2 = clamp01(
        0.25 * visual_typicality
        + 0.25 * auto3_grounding
        + 0.20 * localization_value
        + 0.15 * counting_value
        + 0.10 * recognition_value
        + 0.05 * scene_balance
    )
    return {
        "task_counts": dict(sorted(task_counts.items())),
        "task_coverage": task_coverage,
        "localization_positive": loc_positive,
        "localization_no_object": loc_no_object,
        "localization_small_bbox": loc_small,
        "localization_multi_bbox": loc_multi,
        "counting_hard": hard_count,
        "recognition_positive": rec_positive,
        "no_object_ratio": ratio(loc_no_object, len(loc_records)),
        "localization_value": localization_value,
        "counting_value": counting_value,
        "recognition_value": recognition_value,
        "auto3_grounding": auto3_grounding,
        "scene_balance": scene_balance,
        "visual_typicality": visual_typicality,
        "image_score_v2": image_score_v2,
    }


def load_auto3_pool(
    path: str,
    dataset_root: str,
    limit: int = 0,
    foreground_only: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total = 0
    for record in read_jsonl(path):
        total += 1
        if limit and total > limit:
            break
        task = task_of(record)
        if task not in AUTO3_TASKS:
            continue
        if foreground_only and str(record.get("field") or "") != "foregroundqa":
            continue
        key = image_group_key(record, dataset_root)
        if not key:
            continue
        grouped[key].append(dict(record))

    scored_records: list[dict[str, Any]] = []
    image_meta: dict[str, dict[str, Any]] = {}
    for key, records in grouped.items():
        stats = image_stats(records)
        image_meta[key] = stats
        for record in records:
            score, components = qa_value(record, stats["image_score_v2"])
            item = dict(record)
            item["image_score_v2"] = round(stats["image_score_v2"], 6)
            item["auto3_image_components"] = {
                sub_key: round(float(value), 6)
                for sub_key, value in stats.items()
                if isinstance(value, (int, float))
            }
            item["auto3_qa_score"] = score
            item["auto3_qa_components"] = {sub_key: round(value, 6) for sub_key, value in components.items()}
            item["auto3_group_key"] = key
            scored_records.append(item)
    return scored_records, image_meta


def target_counts(total: int, quotas: Mapping[str, float]) -> dict[str, int]:
    targets = {task: int(math.floor(total * quotas[task])) for task in quotas}
    remainder = total - sum(targets.values())
    for task in quotas:
        if remainder <= 0:
            break
        targets[task] += 1
        remainder -= 1
    return targets


def dedup_key(record: Mapping[str, Any]) -> tuple[str, str, str]:
    return (
        str(record.get("auto3_group_key") or record.get("selected_image_key") or ""),
        normalize_dedup_text(record.get("question")),
        normalize_dedup_text(record.get("answer")),
    )


def rank_key(record: Mapping[str, Any]) -> tuple[float, float, str]:
    return (
        float(record.get("auto3_qa_score") or 0.0),
        float(record.get("image_score_v2") or 0.0),
        str(record.get("id") or ""),
    )


def select_auto3_records(records: Sequence[dict[str, Any]], args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    total_target = min(args.target_qa, len(records))
    targets = target_counts(total_target, TASK_QUOTAS)
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    selected_pairs: set[tuple[str, str, str]] = set()
    image_counts: Counter[str] = Counter()
    image_task_counts: Counter[tuple[str, str]] = Counter()
    task_counts: Counter[str] = Counter()
    loc_positive = 0
    loc_no_object = 0
    loc_multi = 0

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_task[task_of(record)].append(record)
    for task in by_task:
        by_task[task].sort(key=rank_key, reverse=True)

    def can_take(record: dict[str, Any]) -> bool:
        record_id = str(record.get("id") or "")
        group_key = str(record.get("auto3_group_key") or image_group_key(record, args.dataset_root))
        task = task_of(record)
        if record_id in selected_ids or dedup_key(record) in selected_pairs:
            return False
        if image_counts[group_key] >= args.max_qa_per_image:
            return False
        if args.max_same_task_per_image and image_task_counts[(group_key, task)] >= args.max_same_task_per_image:
            return False
        return True

    def take(record: dict[str, Any]) -> bool:
        nonlocal loc_positive, loc_no_object, loc_multi
        if not can_take(record):
            return False
        group_key = str(record.get("auto3_group_key") or image_group_key(record, args.dataset_root))
        task = task_of(record)
        selected.append(record)
        selected_ids.add(str(record.get("id") or ""))
        selected_pairs.add(dedup_key(record))
        image_counts[group_key] += 1
        image_task_counts[(group_key, task)] += 1
        task_counts[task] += 1
        if task == "localization":
            loc_positive += int(is_positive_bbox(record))
            loc_no_object += int(is_no_object(record))
            loc_multi += int(is_multi_bbox(record))
        return True

    loc_target = targets["localization"]
    min_loc_positive = int(math.ceil(loc_target * args.min_localization_positive_ratio))
    max_loc_no_object = int(math.floor(loc_target * args.max_localization_no_object_ratio))
    min_loc_multi = int(math.ceil(loc_target * args.min_localization_multi_ratio))

    loc_records = by_task.get("localization", [])
    loc_buckets = [
        ("positive_bbox", lambda item: is_positive_bbox(item), min_loc_positive),
        ("multi_bbox", lambda item: is_multi_bbox(item), min_loc_multi),
        ("no_object", lambda item: is_no_object(item), max_loc_no_object),
    ]
    for name, predicate, quota in loc_buckets:
        taken_in_bucket = 0
        for record in loc_records:
            if task_counts["localization"] >= loc_target:
                break
            if name == "no_object" and loc_no_object >= max_loc_no_object:
                break
            if not predicate(record):
                continue
            if take(record):
                taken_in_bucket += 1
                if taken_in_bucket >= quota:
                    break

    for record in loc_records:
        if task_counts["localization"] >= loc_target:
            break
        if is_no_object(record) and loc_no_object >= max_loc_no_object:
            continue
        take(record)

    for task in ("counting", "recognition"):
        for record in by_task.get(task, []):
            if task_counts[task] >= targets[task]:
                break
            take(record)

    for record in sorted(records, key=rank_key, reverse=True):
        if len(selected) >= total_target:
            break
        task = task_of(record)
        if task not in AUTO3_TASKS:
            continue
        if task == "localization" and is_no_object(record) and loc_no_object >= max_loc_no_object:
            continue
        take(record)

    summary = summarize_selection(records, selected, args, targets, image_counts)
    return selected, summary


def image_path_for(record: Mapping[str, Any], dataset_root: str, autodl_image_root: str | None) -> str:
    image_rel = str(record.get("selected_image_rel") or record.get("image_rel") or "")
    if autodl_image_root:
        return os.path.join(autodl_image_root, image_rel).replace("\\", "/")
    return image_abs_path(dataset_root, image_rel)


def group_selected(records: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = str(record.get("auto3_group_key") or record.get("selected_image_key") or "")
        if key:
            groups[key].append(record)
    return groups


def sort_group(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        records,
        key=lambda item: (
            TASK_ORDER.get(task_of(item), 99),
            -float(item.get("auto3_qa_score") or 0.0),
            str(item.get("id") or ""),
        ),
    )


def export_sharegpt(records: Sequence[dict[str, Any]], args: argparse.Namespace) -> tuple[int, int]:
    groups = group_selected(records)
    items: list[dict[str, Any]] = []
    total_turns = 0
    for group_key, group_records in groups.items():
        ordered = sort_group(group_records)[: args.max_qa_per_image]
        first = ordered[0]
        conversations: list[dict[str, str]] = []
        task_counts: Counter[str] = Counter()
        qa_ids: list[str] = []
        qa_scores: list[float] = []
        for record in ordered:
            question = str(record.get("question") or "").strip()
            answer = str(record.get("answer") or "").strip()
            if not question or not answer:
                continue
            conversations.append({"from": "human", "value": question})
            conversations.append({"from": "gpt", "value": answer})
            task_counts[task_of(record)] += 1
            qa_ids.append(str(record.get("id") or ""))
            qa_scores.append(float(record.get("auto3_qa_score") or 0.0))
        qa_count = len(conversations) // 2
        if qa_count <= 0:
            continue
        total_turns += qa_count
        items.append(
            {
                "id": group_key.replace(":", "_").replace("/", "_"),
                "image": image_path_for(first, args.dataset_root, args.autodl_image_root),
                "conversations": conversations,
                "meta": {
                    "method": "zhData-v2-auto3-refine",
                    "image_key": group_key,
                    "original_id": first.get("selected_original_id") or first.get("original_id"),
                    "image_rel": first.get("selected_image_rel") or first.get("image_rel"),
                    "scene": first.get("scene"),
                    "qa_count": qa_count,
                    "qa_ids": qa_ids,
                    "auto3_qa_scores": [round(score, 6) for score in qa_scores],
                    "task_counts": dict(sorted(task_counts.items())),
                    "image_score_v2": first.get("image_score_v2"),
                    "image_score_v1": first.get("image_score"),
                },
            }
        )
    items.sort(key=lambda item: str(item.get("id") or ""))
    ensure_parent(args.sharegpt_output)
    with open(args.sharegpt_output, "w", encoding="utf-8") as handle:
        json.dump(items, handle, ensure_ascii=False, indent=2)
    return len(items), total_turns


def describe(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0}
    ordered = sorted(values)
    return {
        "min": min(values),
        "mean": mean(values),
        "p50": quantile(ordered, 0.50),
        "p90": quantile(ordered, 0.90),
        "p95": quantile(ordered, 0.95),
        "max": max(values),
    }


def quantile(ordered: Sequence[float], q: float) -> float:
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(ordered[low])
    weight = pos - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def counts(items: Iterable[Mapping[str, Any]], key: str) -> dict[str, int]:
    counter: Counter[str] = Counter(str(item.get(key) or "unknown") for item in items)
    return dict(sorted(counter.items()))


def summarize_selection(
    records: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
    targets: Mapping[str, int],
    image_counts: Mapping[str, int],
) -> dict[str, Any]:
    loc_selected = [record for record in selected if task_of(record) == "localization"]
    count_selected = [record for record in selected if task_of(record) == "counting"]
    rec_selected = [record for record in selected if task_of(record) == "recognition"]
    score_values = [float(record.get("auto3_qa_score") or 0.0) for record in selected]
    image_scores = [float(record.get("image_score_v2") or 0.0) for record in selected]
    turns = list(image_counts.values())
    loc_positive = sum(1 for record in loc_selected if is_positive_bbox(record))
    loc_no_object = sum(1 for record in loc_selected if is_no_object(record))
    loc_multi = sum(1 for record in loc_selected if is_multi_bbox(record))
    loc_small = sum(1 for record in loc_selected if is_small_bbox(record))
    hard_count = sum(1 for record in count_selected if is_hard_count(record))
    rec_positive = sum(1 for record in rec_selected if is_recognition_positive(record))
    return {
        "method": "zhData-v2-auto3-refine",
        "pool_input": args.pool_input,
        "output": args.output,
        "sharegpt_output": args.sharegpt_output,
        "dataset_root": args.dataset_root,
        "autodl_image_root": args.autodl_image_root,
        "foreground_only": args.foreground_only,
        "pool_auto3_qa": len(records),
        "target_qa": args.target_qa,
        "selected_qa": len(selected),
        "target_images": args.target_images,
        "selected_images": len(image_counts),
        "max_qa_per_image": args.max_qa_per_image,
        "actual_max_qa_per_image": max(turns) if turns else 0,
        "task_targets": dict(targets),
        "task_counts": counts(selected, "task"),
        "scene_counts": counts(selected, "scene"),
        "field_counts": counts(selected, "field"),
        "count_bin_counts": counts(selected, "count_bin"),
        "bbox_size_bin_counts": counts(selected, "bbox_size_bin"),
        "localization": {
            "total": len(loc_selected),
            "positive_bbox": loc_positive,
            "positive_bbox_ratio": ratio(loc_positive, len(loc_selected)),
            "no_object": loc_no_object,
            "no_object_ratio": ratio(loc_no_object, len(loc_selected)),
            "multi_bbox": loc_multi,
            "multi_bbox_ratio": ratio(loc_multi, len(loc_selected)),
            "tiny_or_small_bbox": loc_small,
            "tiny_or_small_bbox_ratio": ratio(loc_small, len(loc_selected)),
        },
        "counting": {
            "total": len(count_selected),
            "hard_count": hard_count,
            "hard_count_ratio": ratio(hard_count, len(count_selected)),
        },
        "recognition": {
            "total": len(rec_selected),
            "positive": rec_positive,
            "positive_ratio": ratio(rec_positive, len(rec_selected)),
        },
        "auto3_qa_score": describe(score_values),
        "image_score_v2": describe(image_scores),
        "turns_per_image": describe([float(value) for value in turns]),
        "estimated_optimizer_steps": int(math.ceil(len(image_counts) / args.gradient_accumulation_steps)) if args.gradient_accumulation_steps > 0 else None,
    }


def write_records(records: Sequence[Mapping[str, Any]], path: str) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_summary_md(summary: Mapping[str, Any], path: str) -> None:
    loc = summary["localization"]
    counting = summary["counting"]
    rec = summary["recognition"]
    lines = [
        "# zhData-v2 Auto3 Refine Summary",
        "",
        f"- Pool input: {summary['pool_input']}",
        f"- Output: {summary['output']}",
        f"- ShareGPT output: {summary['sharegpt_output']}",
        f"- Selected images: {summary['selected_images']}",
        f"- Selected QA: {summary['selected_qa']}",
        f"- Max QA per image: {summary['actual_max_qa_per_image']}",
        f"- Estimated optimizer steps: {summary['estimated_optimizer_steps']}",
        "",
        "## Task Counts",
        "",
        "| Task | Count | Target |",
        "|---|---:|---:|",
    ]
    for task, count in summary.get("task_counts", {}).items():
        lines.append(f"| {task} | {count} | {summary.get('task_targets', {}).get(task, 0)} |")
    lines.extend(
        [
            "",
            "## Auto3 Diagnostics",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Localization positive bbox ratio | {loc['positive_bbox_ratio']:.4f} |",
            f"| Localization no-object ratio | {loc['no_object_ratio']:.4f} |",
            f"| Localization multi-bbox ratio | {loc['multi_bbox_ratio']:.4f} |",
            f"| Localization tiny/small bbox ratio | {loc['tiny_or_small_bbox_ratio']:.4f} |",
            f"| Counting hard ratio | {counting['hard_count_ratio']:.4f} |",
            f"| Recognition positive ratio | {rec['positive_ratio']:.4f} |",
        ]
    )
    write_text(lines, path)


def build_auto3_refine(args: argparse.Namespace) -> dict[str, Any]:
    records, _image_meta = load_auto3_pool(
        args.pool_input,
        args.dataset_root,
        args.limit,
        foreground_only=args.foreground_only,
    )
    if args.target_images > 0:
        ranked_images = sorted(
            group_selected(records).items(),
            key=lambda pair: max(float(item.get("image_score_v2") or 0.0) for item in pair[1]),
            reverse=True,
        )
        keep = {key for key, _records in ranked_images[: args.target_images]}
        records = [record for record in records if str(record.get("auto3_group_key") or "") in keep]
    selected, summary = select_auto3_records(records, args)
    if len(selected) < min(args.target_qa, len(records)) and args.foreground_only and args.allow_background_fallback:
        fallback_records, _ = load_auto3_pool(args.pool_input, args.dataset_root, args.limit, foreground_only=False)
        if args.target_images > 0:
            ranked_images = sorted(
                group_selected(fallback_records).items(),
                key=lambda pair: max(float(item.get("image_score_v2") or 0.0) for item in pair[1]),
                reverse=True,
            )
            keep = {key for key, _records in ranked_images[: args.target_images]}
            fallback_records = [record for record in fallback_records if str(record.get("auto3_group_key") or "") in keep]
        fallback_selected, fallback_summary = select_auto3_records(fallback_records, args)
        if len(fallback_selected) > len(selected):
            selected, summary = fallback_selected, fallback_summary
    write_records(selected, args.output)
    grouped_samples, total_turns = export_sharegpt(selected, args)
    summary["grouped_sharegpt_samples"] = grouped_samples
    summary["grouped_sharegpt_turns"] = total_turns
    write_json(summary, args.summary_json)
    write_summary_md(summary, args.summary_md)
    return summary


def default_output_path(name: str) -> str:
    return os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "qa", f"{name}.jsonl")


def default_sharegpt_path(name: str) -> str:
    return os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "qa", f"{name}_sharegpt_autodl.json")


def default_summary_json_path(name: str) -> str:
    return os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", f"{name}_summary.json")


def default_summary_md_path(name: str) -> str:
    return os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", f"{name}_summary.md")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_name = "zhdata15-auto3-refine"
    parser = argparse.ArgumentParser(description="Build zhData-v2 Auto3 refinement set.")
    parser.add_argument("--pool-input", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "qa", "selected_image_qa_pool.jsonl"))
    parser.add_argument("--dataset-root", default=LOCAL_DATASET_ROOT)
    parser.add_argument("--name", default=default_name)
    parser.add_argument("--output", default=None)
    parser.add_argument("--sharegpt-output", default=None)
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--summary-md", default=None)
    parser.add_argument("--autodl-image-root", default="/root/autodl-tmp/data/dataset/images")
    parser.add_argument("--target-images", type=int, default=10000)
    parser.add_argument("--target-qa", type=int, default=64000)
    parser.add_argument("--max-qa-per-image", type=int, default=8)
    parser.add_argument("--max-same-task-per-image", type=int, default=4)
    parser.add_argument("--min-localization-positive-ratio", type=float, default=0.70)
    parser.add_argument("--max-localization-no-object-ratio", type=float, default=0.15)
    parser.add_argument("--min-localization-multi-ratio", type=float, default=0.15)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--foreground-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--allow-background-fallback", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = default_output_path(args.name)
    if args.sharegpt_output is None:
        args.sharegpt_output = default_sharegpt_path(args.name)
    if args.summary_json is None:
        args.summary_json = default_summary_json_path(args.name)
    if args.summary_md is None:
        args.summary_md = default_summary_md_path(args.name)
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = build_auto3_refine(args)
    print(
        json.dumps(
            {
                "selected_images": summary["selected_images"],
                "selected_qa": summary["selected_qa"],
                "sharegpt_output": summary["sharegpt_output"],
                "summary_json": args.summary_json,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
