"""Build zhData-v3 Auto3 calibrated refinement data.

The v3 selector fixes the v2 bias toward positive and hard samples by adding
explicit zero-count, negative-recognition, and scene-aware localization quotas.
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
from typing import Any, Callable

from zhdata.eval.exclusion import build_eval_excluder, excluder_summary, is_eval_excluded
from zhdata.selection.qa_selector import answer_quality, clamp01, identity_key, normalize_dedup_text, safe_int
from zhdata.utils.io import ensure_parent, read_jsonl, write_json, write_text
from zhdata.utils.paths import LOCAL_DATASET_ROOT, LOCAL_OUTPUTS_ROOT, image_abs_path

METHOD = "zhData-v3-auto3-calibrated-refine"
AUTO3_TASKS = ("localization", "counting", "recognition")
TASK_QUOTAS = {"localization": 0.40, "counting": 0.35, "recognition": 0.25}
COUNTING_BIN_QUOTAS = {"0": 0.40, "1": 0.20, "2-3": 0.20, "4+": 0.20}
RECOGNITION_BUCKET_QUOTAS = {
    "yesno_positive": 0.30,
    "yesno_negative": 0.25,
    "vehicle_type_list": 0.25,
    "scene_event": 0.20,
}
LOCALIZATION_SCENE_TARGETS = {"accident", "jam"}
COUNTING_PRIORITY_OBJECTS = {"traffic_cone", "person", "diversion_sign", "vehicle", "car", "truck"}
VEHICLE_TYPE_TERMS = {"vehicle", "car", "truck", "bus", "motorcycle", "bike", "administration", "farm", "sweep"}
SCENE_EVENT_TERMS = {
    "accident",
    "collision",
    "construction",
    "dense",
    "fire",
    "firesmoke",
    "fog",
    "jam",
    "rain",
    "roll_over",
    "smoke",
    "snow",
    "spill",
    "traffic_cone",
    "weather",
    "wreck",
}
HARD_SCENES = {"accident", "construction", "firesmoke", "jam"}
TASK_ORDER = {"recognition": 0, "counting": 1, "localization": 2}


def task_of(record: Mapping[str, Any]) -> str:
    return str(record.get("task") or "unknown")


def image_group_key(record: Mapping[str, Any], dataset_root: str) -> str:
    return str(record.get("selected_image_key") or identity_key(record, dataset_root))


def answer_text(record: Mapping[str, Any]) -> str:
    return str(record.get("answer") or "").strip().lower()


def question_text(record: Mapping[str, Any]) -> str:
    return str(record.get("question") or "").strip().lower()


def object_terms(record: Mapping[str, Any]) -> set[str]:
    return {str(item).lower() for item in (record.get("object_classes") or [])}


def positive_terms(record: Mapping[str, Any]) -> set[str]:
    return {str(item).lower() for item in (record.get("positive_labels") or [])}


def is_yesno_answer(record: Mapping[str, Any]) -> bool:
    text = answer_text(record)
    return text.startswith("yes") or text.startswith("no")


def is_negative_answer(record: Mapping[str, Any]) -> bool:
    text = answer_text(record)
    return text.startswith("no") or " no " in f" {text} " or "there are 0" in text or "there is no" in text


def is_no_object(record: Mapping[str, Any]) -> bool:
    return bool(record.get("no_object_answer")) or safe_int(record.get("gt_count")) == 0 and safe_int(record.get("bbox_count")) == 0


def is_positive_bbox(record: Mapping[str, Any]) -> bool:
    return task_of(record) == "localization" and safe_int(record.get("bbox_count")) > 0


def is_multi_bbox(record: Mapping[str, Any]) -> bool:
    return safe_int(record.get("bbox_count")) >= 2


def bbox_bin(record: Mapping[str, Any]) -> str:
    return str(record.get("bbox_size_bin") or "unknown").lower()


def count_bin(record: Mapping[str, Any]) -> str:
    return str(record.get("count_bin") or "unknown")


def traffic_relevance(record: Mapping[str, Any]) -> float:
    hits = (object_terms(record) | positive_terms(record)) & (COUNTING_PRIORITY_OBJECTS | VEHICLE_TYPE_TERMS | SCENE_EVENT_TERMS)
    return clamp01(len(hits) / 4.0)


def image_score(record: Mapping[str, Any]) -> float:
    return clamp01(float(record.get("image_score_v2") or record.get("image_score") or 0.0))


def counting_bucket(record: Mapping[str, Any]) -> str:
    return count_bin(record)


def localization_bucket(record: Mapping[str, Any]) -> str:
    if not is_positive_bbox(record):
        return "no_object"
    scene = str(record.get("scene") or "")
    if scene in LOCALIZATION_SCENE_TARGETS:
        return "accident_jam_positive"
    size = bbox_bin(record)
    if size in {"small", "tiny"}:
        return "small_positive"
    if size == "medium":
        return "medium_positive"
    if size == "large":
        return "large_positive"
    if is_multi_bbox(record):
        return "multi_positive"
    return "positive_other"


def recognition_bucket(record: Mapping[str, Any]) -> str:
    terms = object_terms(record) | positive_terms(record)
    text = question_text(record) + " " + answer_text(record)
    if is_yesno_answer(record) and is_negative_answer(record):
        return "yesno_negative"
    if is_yesno_answer(record):
        return "yesno_positive"
    if terms & VEHICLE_TYPE_TERMS or any(term in text for term in ["type", "types", "vehicle", "car", "truck", "bus", "motorcycle"]):
        return "vehicle_type_list"
    if terms & SCENE_EVENT_TERMS or any(term in text for term in SCENE_EVENT_TERMS):
        return "scene_event"
    return "recognition_other"


def task_bucket(record: Mapping[str, Any]) -> str:
    task = task_of(record)
    if task == "counting":
        return counting_bucket(record)
    if task == "localization":
        return localization_bucket(record)
    if task == "recognition":
        return recognition_bucket(record)
    return "unknown"


def calibration_value(record: Mapping[str, Any]) -> float:
    task = task_of(record)
    if task == "counting":
        return {"0": 1.0, "1": 0.65, "2-3": 0.55, "4+": 0.70}.get(count_bin(record), 0.35)
    if task == "localization":
        scene = str(record.get("scene") or "")
        value = 0.30
        value += 0.35 if is_positive_bbox(record) else 0.05
        value += 0.20 if scene in LOCALIZATION_SCENE_TARGETS else 0.0
        value += 0.10 if bbox_bin(record) in {"small", "tiny"} else 0.05 if bbox_bin(record) in {"medium", "large"} else 0.0
        value += 0.05 if is_multi_bbox(record) else 0.0
        return clamp01(value)
    if task == "recognition":
        bucket = recognition_bucket(record)
        return {"yesno_negative": 1.0, "vehicle_type_list": 0.80, "scene_event": 0.75, "yesno_positive": 0.65}.get(bucket, 0.45)
    return 0.0


def bucket_priority(record: Mapping[str, Any]) -> float:
    task = task_of(record)
    bucket = task_bucket(record)
    if task == "counting":
        return {"0": 1.0, "1": 0.70, "2-3": 0.65, "4+": 0.75}.get(bucket, 0.40)
    if task == "localization":
        return {
            "accident_jam_positive": 1.0,
            "small_positive": 0.90,
            "medium_positive": 0.80,
            "large_positive": 0.70,
            "multi_positive": 0.75,
            "no_object": 0.45,
            "positive_other": 0.60,
        }.get(bucket, 0.40)
    if task == "recognition":
        return {"yesno_negative": 1.0, "vehicle_type_list": 0.85, "scene_event": 0.80, "yesno_positive": 0.70}.get(bucket, 0.45)
    return 0.0


def qa_score_v3(record: Mapping[str, Any]) -> tuple[float, dict[str, float]]:
    components = {
        "image_score_v2": image_score(record),
        "task_bucket_priority": bucket_priority(record),
        "calibration_value": calibration_value(record),
        "traffic_relevance": traffic_relevance(record),
        "answer_quality": answer_quality(record),
    }
    score = (
        0.25 * components["image_score_v2"]
        + 0.30 * components["task_bucket_priority"]
        + 0.20 * components["calibration_value"]
        + 0.15 * components["traffic_relevance"]
        + 0.10 * components["answer_quality"]
    )
    return round(clamp01(score), 6), {key: round(value, 6) for key, value in components.items()}


def dedup_key(record: Mapping[str, Any]) -> tuple[str, str, str]:
    return (
        str(record.get("auto3_group_key") or record.get("selected_image_key") or ""),
        normalize_dedup_text(record.get("question")),
        normalize_dedup_text(record.get("answer")),
    )


def rank_key(record: Mapping[str, Any]) -> tuple[float, float, str]:
    return (
        float(record.get("qa_score_v3") or 0.0),
        image_score(record),
        str(record.get("id") or ""),
    )


def ratio(numerator: int, denominator: int) -> float:
    return 0.0 if denominator <= 0 else numerator / denominator


def target_counts(total: int, quotas: Mapping[str, float]) -> dict[str, int]:
    targets = {key: int(math.floor(total * value)) for key, value in quotas.items()}
    remainder = total - sum(targets.values())
    for key in quotas:
        if remainder <= 0:
            break
        targets[key] += 1
        remainder -= 1
    return targets


def load_pool(args: argparse.Namespace) -> list[dict[str, Any]]:
    excluder = build_eval_excluder(args.exclude_jsonl or [], args.dataset_root)
    records: list[dict[str, Any]] = []
    total = 0
    excluded = 0
    for record in read_jsonl(args.pool_input):
        total += 1
        if args.limit and total > args.limit:
            break
        task = task_of(record)
        if task not in AUTO3_TASKS:
            continue
        if args.foreground_only and str(record.get("field") or "") != "foregroundqa":
            continue
        if is_eval_excluded(record, excluder, args.dataset_root):
            excluded += 1
            continue
        group_key = image_group_key(record, args.dataset_root)
        if not group_key:
            continue
        item = dict(record)
        item["auto3_group_key"] = group_key
        score, components = qa_score_v3(item)
        item["qa_score_v3"] = score
        item["qa_score_v3_components"] = components
        item["calibration_bucket"] = task_bucket(item)
        records.append(item)
    args._load_summary = {"pool_scanned": total, "pool_after_filter": len(records), "pool_excluded": excluded, "excluder": excluder_summary(excluder)}
    return records


def group_selected(records: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        key = str(record.get("auto3_group_key") or record.get("selected_image_key") or "")
        if key:
            groups[key].append(record)
    return groups


def filter_target_images(records: list[dict[str, Any]], target_images: int) -> list[dict[str, Any]]:
    if target_images <= 0:
        return records
    ranked_images = sorted(
        group_selected(records).items(),
        key=lambda pair: max(float(item.get("qa_score_v3") or 0.0) for item in pair[1]),
        reverse=True,
    )
    keep = {key for key, _items in ranked_images[:target_images]}
    return [record for record in records if str(record.get("auto3_group_key") or "") in keep]


class Selector:
    def __init__(self, args: argparse.Namespace, total_target: int) -> None:
        self.args = args
        self.total_target = total_target
        self.selected: list[dict[str, Any]] = []
        self.selected_ids: set[str] = set()
        self.selected_pairs: set[tuple[str, str, str]] = set()
        self.image_counts: Counter[str] = Counter()
        self.image_task_counts: Counter[tuple[str, str]] = Counter()
        self.task_counts: Counter[str] = Counter()
        self.bucket_counts: Counter[str] = Counter()

    def can_take(self, record: Mapping[str, Any]) -> bool:
        record_id = str(record.get("id") or "")
        group_key = str(record.get("auto3_group_key") or image_group_key(record, self.args.dataset_root))
        task = task_of(record)
        if record_id in self.selected_ids or dedup_key(record) in self.selected_pairs:
            return False
        if self.image_counts[group_key] >= self.args.max_qa_per_image:
            return False
        if self.args.max_same_task_per_image and self.image_task_counts[(group_key, task)] >= self.args.max_same_task_per_image:
            return False
        return True

    def take(self, record: dict[str, Any]) -> bool:
        if not self.can_take(record):
            return False
        group_key = str(record.get("auto3_group_key") or image_group_key(record, self.args.dataset_root))
        task = task_of(record)
        self.selected.append(record)
        self.selected_ids.add(str(record.get("id") or ""))
        self.selected_pairs.add(dedup_key(record))
        self.image_counts[group_key] += 1
        self.image_task_counts[(group_key, task)] += 1
        self.task_counts[task] += 1
        self.bucket_counts[f"{task}|{task_bucket(record)}"] += 1
        return True

    def selection_order(self, records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        def key(record: Mapping[str, Any]) -> tuple[int, int, float, float, str]:
            group_key = str(record.get("auto3_group_key") or image_group_key(record, self.args.dataset_root))
            existing = 1 if self.image_counts[group_key] > 0 else 0
            remaining_slots = self.args.max_qa_per_image - self.image_counts[group_key]
            return (
                existing,
                remaining_slots,
                float(record.get("qa_score_v3") or 0.0),
                image_score(record),
                str(record.get("id") or ""),
            )

        return sorted(records, key=key, reverse=True)

    def fill_bucket(
        self,
        records: Sequence[dict[str, Any]],
        target: int,
        predicate: Callable[[dict[str, Any]], bool],
        task_limit: str | None = None,
    ) -> int:
        taken = 0
        for record in self.selection_order(records):
            if len(self.selected) >= self.total_target:
                break
            task = task_of(record)
            if task_limit and task != task_limit:
                continue
            if self.task_counts[task] >= self.args._task_targets.get(task, 0):
                break
            if not predicate(record):
                continue
            if self.take(record):
                taken += 1
        return taken


def select_records(records: Sequence[dict[str, Any]], args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    total_target = min(args.target_qa, len(records))
    task_targets = target_counts(total_target, TASK_QUOTAS)
    args._task_targets = task_targets
    selector = Selector(args, total_target)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_task[task_of(record)].append(record)
    for task in by_task:
        by_task[task].sort(key=rank_key, reverse=True)

    counting_targets = target_counts(task_targets["counting"], COUNTING_BIN_QUOTAS)
    for bucket, target in counting_targets.items():
        selector.fill_bucket(by_task["counting"], target, lambda item, b=bucket: count_bin(item) == b and selector.bucket_counts[f"counting|{b}"] < target, task_limit="counting")

    loc_target = task_targets["localization"]
    loc_records = by_task["localization"]
    loc_min_positive = int(math.ceil(loc_target * args.min_localization_positive_ratio))
    loc_max_no_object = int(math.floor(loc_target * args.max_localization_no_object_ratio))
    loc_min_accident_jam = int(math.ceil(loc_target * args.min_localization_accident_jam_ratio))
    loc_size_targets = {
        "small": int(math.floor(loc_target * args.target_localization_small_ratio)),
        "medium": int(math.floor(loc_target * args.target_localization_medium_ratio)),
        "large": int(math.floor(loc_target * args.target_localization_large_ratio)),
    }
    selector.fill_bucket(
        loc_records,
        loc_min_accident_jam,
        lambda item: is_positive_bbox(item) and str(item.get("scene") or "") in LOCALIZATION_SCENE_TARGETS and selector.bucket_counts["localization|accident_jam_positive"] < loc_min_accident_jam,
        task_limit="localization",
    )
    for size, target in loc_size_targets.items():
        selector.fill_bucket(
            loc_records,
            target,
            lambda item, s=size: is_positive_bbox(item) and bbox_bin(item) == s and selector.bucket_counts[f"localization|{s}_positive"] < target,
            task_limit="localization",
        )
    selector.fill_bucket(
        loc_records,
        int(math.ceil(loc_target * args.min_localization_multi_ratio)),
        lambda item: is_positive_bbox(item) and is_multi_bbox(item) and selector.bucket_counts["localization|multi_positive"] < int(math.ceil(loc_target * args.min_localization_multi_ratio)),
        task_limit="localization",
    )
    for record in loc_records:
        if selector.task_counts["localization"] >= loc_target:
            break
        if not is_positive_bbox(record) and selector.bucket_counts["localization|no_object"] >= loc_max_no_object:
            continue
        if is_positive_bbox(record) or selector.task_counts["localization"] >= loc_min_positive:
            selector.take(record)

    recognition_targets = target_counts(task_targets["recognition"], RECOGNITION_BUCKET_QUOTAS)
    for bucket, target in recognition_targets.items():
        selector.fill_bucket(by_task["recognition"], target, lambda item, b=bucket: recognition_bucket(item) == b and selector.bucket_counts[f"recognition|{b}"] < target, task_limit="recognition")

    for task in AUTO3_TASKS:
        target = task_targets[task]
        for record in selector.selection_order(by_task.get(task, [])):
            if selector.task_counts[task] >= target:
                break
            if task == "localization" and not is_positive_bbox(record) and selector.bucket_counts["localization|no_object"] >= loc_max_no_object:
                continue
            selector.take(record)

    for record in selector.selection_order(records):
        if len(selector.selected) >= total_target:
            break
        task = task_of(record)
        if selector.task_counts[task] >= task_targets.get(task, 0):
            continue
        if task == "localization" and not is_positive_bbox(record) and selector.bucket_counts["localization|no_object"] >= loc_max_no_object:
            continue
        selector.take(record)

    summary = summarize(records, selector.selected, args, task_targets, selector)
    return selector.selected, summary


def image_path_for(record: Mapping[str, Any], dataset_root: str, autodl_image_root: str | None) -> str:
    image_rel = str(record.get("selected_image_rel") or record.get("image_rel") or "")
    if autodl_image_root:
        return os.path.join(autodl_image_root, image_rel).replace("\\", "/")
    return image_abs_path(dataset_root, image_rel)


def sort_group(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return sorted(
        records,
        key=lambda item: (
            TASK_ORDER.get(task_of(item), 99),
            -float(item.get("qa_score_v3") or 0.0),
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
        qa_ids: list[str] = []
        qa_scores: list[float] = []
        task_counts: Counter[str] = Counter()
        count_bins: Counter[str] = Counter()
        bbox_bins: Counter[str] = Counter()
        buckets: Counter[str] = Counter()
        for record in ordered:
            question = str(record.get("question") or "").strip()
            answer = str(record.get("answer") or "").strip()
            if not question or not answer:
                continue
            conversations.append({"from": "human", "value": question})
            conversations.append({"from": "gpt", "value": answer})
            qa_ids.append(str(record.get("id") or ""))
            qa_scores.append(float(record.get("qa_score_v3") or 0.0))
            task_counts[task_of(record)] += 1
            count_bins[count_bin(record)] += 1
            bbox_bins[bbox_bin(record)] += 1
            buckets[f"{task_of(record)}|{task_bucket(record)}"] += 1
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
                    "method": METHOD,
                    "image_key": group_key,
                    "original_id": first.get("selected_original_id") or first.get("original_id"),
                    "image_rel": first.get("selected_image_rel") or first.get("image_rel"),
                    "scene": first.get("scene"),
                    "qa_count": qa_count,
                    "qa_ids": qa_ids,
                    "qa_score_v3": [round(score, 6) for score in qa_scores],
                    "task_counts": dict(sorted(task_counts.items())),
                    "count_bin_counts": dict(sorted(count_bins.items())),
                    "bbox_size_bin_counts": dict(sorted(bbox_bins.items())),
                    "calibration_bucket_counts": dict(sorted(buckets.items())),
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


def selected_image_task_max(selector: Selector) -> int:
    return max(selector.image_task_counts.values()) if selector.image_task_counts else 0


def summarize(
    records: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
    task_targets: Mapping[str, int],
    selector: Selector,
) -> dict[str, Any]:
    loc = [record for record in selected if task_of(record) == "localization"]
    cnt = [record for record in selected if task_of(record) == "counting"]
    rec = [record for record in selected if task_of(record) == "recognition"]
    image_turns = list(selector.image_counts.values())
    loc_positive = sum(1 for record in loc if is_positive_bbox(record))
    loc_no_object = len(loc) - loc_positive
    loc_accident_jam = sum(1 for record in loc if str(record.get("scene") or "") in LOCALIZATION_SCENE_TARGETS)
    rec_negative = sum(1 for record in rec if recognition_bucket(record) == "yesno_negative")
    rec_positive = sum(1 for record in rec if recognition_bucket(record) == "yesno_positive")
    return {
        "method": METHOD,
        "pool_input": args.pool_input,
        "output": args.output,
        "sharegpt_output": args.sharegpt_output,
        "dataset_root": args.dataset_root,
        "autodl_image_root": args.autodl_image_root,
        "foreground_only": args.foreground_only,
        **getattr(args, "_load_summary", {}),
        "target_qa": args.target_qa,
        "selected_qa": len(selected),
        "target_images": args.target_images,
        "selected_images": len(selector.image_counts),
        "max_qa_per_image": args.max_qa_per_image,
        "actual_max_qa_per_image": max(image_turns) if image_turns else 0,
        "max_same_task_per_image": args.max_same_task_per_image,
        "actual_max_same_task_per_image": selected_image_task_max(selector),
        "task_targets": dict(task_targets),
        "task_counts": counts(selected, "task"),
        "scene_counts": counts(selected, "scene"),
        "field_counts": counts(selected, "field"),
        "count_bin_counts": counts(selected, "count_bin"),
        "bbox_size_bin_counts": counts(selected, "bbox_size_bin"),
        "calibration_bucket_counts": dict(sorted(selector.bucket_counts.items())),
        "localization": {
            "total": len(loc),
            "positive_bbox": loc_positive,
            "positive_bbox_ratio": ratio(loc_positive, len(loc)),
            "no_object": loc_no_object,
            "no_object_ratio": ratio(loc_no_object, len(loc)),
            "accident_jam": loc_accident_jam,
            "accident_jam_ratio": ratio(loc_accident_jam, len(loc)),
            "small_bbox": sum(1 for record in loc if bbox_bin(record) in {"small", "tiny"}),
            "medium_bbox": sum(1 for record in loc if bbox_bin(record) == "medium"),
            "large_bbox": sum(1 for record in loc if bbox_bin(record) == "large"),
            "multi_bbox": sum(1 for record in loc if is_multi_bbox(record)),
        },
        "counting": {
            "total": len(cnt),
            "count_bin_counts": counts(cnt, "count_bin"),
            "zero_count": sum(1 for record in cnt if count_bin(record) == "0"),
            "zero_count_ratio": ratio(sum(1 for record in cnt if count_bin(record) == "0"), len(cnt)),
            "hard_count": sum(1 for record in cnt if count_bin(record) in {"2-3", "4+"}),
            "hard_count_ratio": ratio(sum(1 for record in cnt if count_bin(record) in {"2-3", "4+"}), len(cnt)),
        },
        "recognition": {
            "total": len(rec),
            "bucket_counts": dict(sorted(Counter(recognition_bucket(record) for record in rec).items())),
            "yesno_positive": rec_positive,
            "yesno_negative": rec_negative,
            "yesno_negative_ratio": ratio(rec_negative, len(rec)),
        },
        "qa_score_v3": describe([float(record.get("qa_score_v3") or 0.0) for record in selected]),
        "turns_per_image": describe([float(value) for value in image_turns]),
        "estimated_optimizer_steps": int(math.ceil(len(selector.image_counts) / args.gradient_accumulation_steps)) if args.gradient_accumulation_steps > 0 else None,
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
        "# zhData-v3 Auto3 Calibrated Refine Summary",
        "",
        f"- Pool input: {summary['pool_input']}",
        f"- Output: {summary['output']}",
        f"- ShareGPT output: {summary['sharegpt_output']}",
        f"- Selected images: {summary['selected_images']}",
        f"- Selected QA: {summary['selected_qa']}",
        f"- Max QA per image: {summary['actual_max_qa_per_image']}",
        f"- Max same-task per image: {summary['actual_max_same_task_per_image']}",
        f"- Estimated optimizer steps: {summary['estimated_optimizer_steps']}",
        "",
        "## Task Counts",
        "",
        "| Task | Count | Target |",
        "|---|---:|---:|",
    ]
    for task, target in summary.get("task_targets", {}).items():
        lines.append(f"| {task} | {summary.get('task_counts', {}).get(task, 0)} | {target} |")
    lines.extend(
        [
            "",
            "## Calibration Diagnostics",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Counting zero-count ratio | {counting['zero_count_ratio']:.4f} |",
            f"| Counting hard-count ratio | {counting['hard_count_ratio']:.4f} |",
            f"| Localization positive bbox ratio | {loc['positive_bbox_ratio']:.4f} |",
            f"| Localization no-object ratio | {loc['no_object_ratio']:.4f} |",
            f"| Localization accident+jam ratio | {loc['accident_jam_ratio']:.4f} |",
            f"| Recognition yes/no negative ratio | {rec['yesno_negative_ratio']:.4f} |",
        ]
    )
    write_text(lines, path)


def build_auto3_calibrated_refine(args: argparse.Namespace) -> dict[str, Any]:
    records = load_pool(args)
    if args.prefilter_target_images:
        records = filter_target_images(records, args.target_images)
    selected, summary = select_records(records, args)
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
    default_name = "zhdata15-auto3-calibrated-refine"
    parser = argparse.ArgumentParser(description="Build zhData-v3 Auto3 calibrated refinement set.")
    parser.add_argument("--pool-input", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "qa", "selected_image_qa_pool.jsonl"))
    parser.add_argument("--dataset-root", default=LOCAL_DATASET_ROOT)
    parser.add_argument("--name", default=default_name)
    parser.add_argument("--output", default=None)
    parser.add_argument("--sharegpt-output", default=None)
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--summary-md", default=None)
    parser.add_argument("--autodl-image-root", default="/root/autodl-tmp/data/dataset/images")
    parser.add_argument("--target-images", type=int, default=10000)
    parser.add_argument("--prefilter-target-images", action="store_true")
    parser.add_argument("--target-qa", type=int, default=64000)
    parser.add_argument("--max-qa-per-image", type=int, default=8)
    parser.add_argument("--max-same-task-per-image", type=int, default=4)
    parser.add_argument("--min-localization-positive-ratio", type=float, default=0.85)
    parser.add_argument("--max-localization-no-object-ratio", type=float, default=0.15)
    parser.add_argument("--min-localization-accident-jam-ratio", type=float, default=0.35)
    parser.add_argument("--target-localization-small-ratio", type=float, default=0.35)
    parser.add_argument("--target-localization-medium-ratio", type=float, default=0.30)
    parser.add_argument("--target-localization-large-ratio", type=float, default=0.20)
    parser.add_argument("--min-localization-multi-ratio", type=float, default=0.15)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--foreground-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exclude-jsonl", action="append", default=[])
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
    summary = build_auto3_calibrated_refine(args)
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
