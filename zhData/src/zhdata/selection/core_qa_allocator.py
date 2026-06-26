"""QA allocation for zhData-Core-XML selected images."""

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
    count_difficulty,
    identity_key,
    load_selected_images,
    normalize_dedup_text,
    positive_evidence,
)
from zhdata.utils.io import ensure_parent, read_jsonl, write_json, write_text
from zhdata.utils.paths import AUTODL_DATASET_ROOT, LOCAL_DATASET_ROOT, LOCAL_OUTPUTS_ROOT


TASKS = ["recognition", "counting", "localization", "reasoning", "background"]


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def find_selected_image(qa_record: Mapping[str, Any], selected: Mapping[str, Mapping[str, Any]], dataset_root: str) -> Mapping[str, Any] | None:
    from zhdata.selection.qa_selector import find_selected_image as old_find

    return old_find(qa_record, selected, dataset_root)


def merge_image_record(qa_record: Mapping[str, Any], image_record: Mapping[str, Any], dataset_root: str) -> dict[str, Any]:
    item = dict(qa_record)
    item["image_score"] = float(image_record.get("image_core_score") or image_record.get("image_score") or 0.0)
    item["image_core_score"] = float(image_record.get("image_core_score") or item["image_score"])
    item["visual_typicality"] = float(image_record.get("visual_typicality") or 0.0)
    item["visual_cluster"] = image_record.get("visual_cluster")
    item["xml_traffic_score"] = float(image_record.get("xml_traffic_score") or 0.0)
    item["xml_object_classes"] = image_record.get("object_classes") or []
    item["xml_bbox_count"] = int(image_record.get("bbox_count") or 0)
    item["xml_small_bbox_count"] = int(image_record.get("small_bbox_count") or 0)
    item["xml_medium_bbox_count"] = int(image_record.get("medium_bbox_count") or 0)
    item["xml_large_bbox_count"] = int(image_record.get("large_bbox_count") or 0)
    item["selected_image_key"] = identity_key(image_record, dataset_root)
    item["selected_original_id"] = image_record.get("original_id")
    item["selected_image_rel"] = image_record.get("image_rel")
    return item


def build_core_qa_pool(args: argparse.Namespace) -> dict[str, Any]:
    selected = load_selected_images(args.selected_images, args.dataset_root)
    kept = 0
    scanned = 0
    missing = 0
    task_counts: Counter[str] = Counter()
    ensure_parent(args.pool_output)
    with open(args.pool_output, "w", encoding="utf-8") as handle:
        for record in read_jsonl(args.qa_input):
            scanned += 1
            if args.limit and scanned > args.limit:
                break
            image_record = find_selected_image(record, selected, args.dataset_root)
            if image_record is None:
                missing += 1
                continue
            item = merge_image_record(record, image_record, args.dataset_root)
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            kept += 1
            task_counts[str(item.get("task") or "unknown")] += 1
    summary = {
        "qa_input": args.qa_input,
        "selected_images": args.selected_images,
        "pool_output": args.pool_output,
        "total_qa_scanned": scanned,
        "kept_qa": kept,
        "missing_image_match": missing,
        "task_counts": dict(sorted(task_counts.items())),
    }
    return summary


def load_task_quota(path: str | None) -> dict[str, float]:
    if not path or not os.path.exists(path):
        return {"recognition": 0.25, "counting": 0.25, "localization": 0.25, "reasoning": 0.15, "background": 0.10}
    with open(path, "r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    quota = data.get("task_quota", data)
    return {task: float(quota.get(task, 0.0)) for task in TASKS}


def task_targets(total_target: int, quotas: Mapping[str, float]) -> dict[str, int]:
    norm_total = sum(max(0.0, quotas.get(task, 0.0)) for task in TASKS)
    normalized = {task: (max(0.0, quotas.get(task, 0.0)) / norm_total if norm_total > 0 else 1.0 / len(TASKS)) for task in TASKS}
    targets = {task: int(math.floor(total_target * normalized[task])) for task in TASKS}
    remainder = total_target - sum(targets.values())
    for task in sorted(TASKS, key=lambda name: normalized[name], reverse=True):
        if remainder <= 0:
            break
        targets[task] += 1
        remainder -= 1
    return targets


def answer_has_number(record: Mapping[str, Any]) -> bool:
    return bool(re.search(r"\d+", str(record.get("answer") or "")))


def core_qa_score(record: Mapping[str, Any]) -> tuple[float, dict[str, float]]:
    task = str(record.get("task") or "")
    count_balance = 0.0
    if task == "counting":
        count_bin = str(record.get("count_bin") or "")
        count_balance = {"0": 1.0, "1": 0.9, "2-3": 0.9, "4+": 1.0}.get(count_bin, 0.3)
    loc_balance = 0.0
    if task == "localization":
        loc_balance = 1.0 if int(record.get("bbox_count") or 0) > 0 or int(record.get("xml_bbox_count") or 0) > 0 else 0.4
    recognition_balance = 0.0
    if task == "recognition":
        answer = str(record.get("answer") or "").lower()
        recognition_balance = 1.0 if "yes" in answer or "no" in answer else 0.8
    components = {
        "image_score": clamp01(float(record.get("image_core_score") or record.get("image_score") or 0.0)),
        "positive_evidence": positive_evidence(record),
        "difficulty_evidence": clamp01(count_difficulty(record) if task == "counting" else float(record.get("xml_traffic_score") or 0.0)),
        "answer_quality": answer_quality(record),
        "calibration": max(count_balance, loc_balance, recognition_balance, 0.5 if task in {"reasoning", "background"} else 0.0),
    }
    score = (
        0.30 * components["image_score"]
        + 0.20 * components["positive_evidence"]
        + 0.20 * components["difficulty_evidence"]
        + 0.15 * components["answer_quality"]
        + 0.15 * components["calibration"]
    )
    return round(clamp01(score), 6), {key: round(value, 6) for key, value in components.items()}


def score_records(pool_input: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for record in read_jsonl(pool_input):
        item = dict(record)
        score, components = core_qa_score(item)
        item["qa_score"] = score
        item["qa_score_components"] = components
        records.append(item)
    return records


def can_take(
    record: Mapping[str, Any],
    *,
    selected_ids: set[str],
    qa_pairs: set[tuple[str, str, str]],
    image_counts: Counter[str],
    task_image_counts: Counter[tuple[str, str]],
    args: argparse.Namespace,
) -> bool:
    record_id = str(record.get("id") or "")
    if record_id and record_id in selected_ids:
        return False
    image_key = str(record.get("selected_image_key") or identity_key(record, args.dataset_root))
    if image_counts[image_key] >= args.max_qa_per_image:
        return False
    task = str(record.get("task") or "unknown")
    if task_image_counts[(image_key, task)] >= args.max_same_task_per_image:
        return False
    pair = (image_key, normalize_dedup_text(record.get("question")), normalize_dedup_text(record.get("answer")))
    return pair not in qa_pairs


def select_qas(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records = score_records(args.pool_input)
    total_target = min(args.target_qa, len(records))
    quotas = load_task_quota(args.task_quota)
    targets = task_targets(total_target, quotas)
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    qa_pairs: set[tuple[str, str, str]] = set()
    image_counts: Counter[str] = Counter()
    task_image_counts: Counter[tuple[str, str]] = Counter()
    task_counts: Counter[str] = Counter()

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_task[str(record.get("task") or "unknown")].append(record)
    for task in by_task:
        by_task[task].sort(key=lambda item: float(item.get("qa_score") or 0.0), reverse=True)

    def take(record: dict[str, Any]) -> bool:
        if not can_take(
            record,
            selected_ids=selected_ids,
            qa_pairs=qa_pairs,
            image_counts=image_counts,
            task_image_counts=task_image_counts,
            args=args,
        ):
            return False
        image_key = str(record.get("selected_image_key") or identity_key(record, args.dataset_root))
        task = str(record.get("task") or "unknown")
        selected.append(record)
        selected_ids.add(str(record.get("id") or ""))
        qa_pairs.add((image_key, normalize_dedup_text(record.get("question")), normalize_dedup_text(record.get("answer"))))
        image_counts[image_key] += 1
        task_image_counts[(image_key, task)] += 1
        task_counts[task] += 1
        return True

    for task, target in targets.items():
        for record in by_task.get(task, []):
            if task_counts[task] >= target:
                break
            take(record)

    for record in sorted(records, key=lambda item: float(item.get("qa_score") or 0.0), reverse=True):
        if len(selected) >= total_target:
            break
        take(record)

    summary = summarize(records, selected, args, quotas, targets, image_counts, task_image_counts)
    return selected, summary


def grouped_sharegpt(records: Sequence[Mapping[str, Any]], dataset_root: str, autodl_image_root: str | None) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        image_key = str(record.get("selected_image_key") or identity_key(record, dataset_root))
        grouped[image_key].append(record)

    data: list[dict[str, Any]] = []
    for image_key, group in grouped.items():
        ordered = sorted(group, key=lambda item: (str(item.get("task") or ""), -float(item.get("qa_score") or 0.0)))
        image_rel = str(ordered[0].get("image_rel") or ordered[0].get("selected_image_rel") or "")
        image_path = os.path.join(autodl_image_root, image_rel).replace("\\", "/") if autodl_image_root else os.path.join(dataset_root, "images", image_rel)
        conversations = []
        for record in ordered:
            conversations.append({"from": "human", "value": str(record.get("question") or "")})
            conversations.append({"from": "gpt", "value": str(record.get("answer") or "")})
        task_counts = Counter(str(record.get("task") or "unknown") for record in ordered)
        data.append({
            "id": image_key,
            "image": image_path,
            "conversations": conversations,
            "meta": {
                "method": "zhData-Core-XML",
                "image_rel": image_rel,
                "qa_ids": [record.get("id") for record in ordered],
                "task_counts": dict(sorted(task_counts.items())),
                "qa_scores": [record.get("qa_score") for record in ordered],
                "image_core_score": ordered[0].get("image_core_score"),
                "xml_traffic_score": ordered[0].get("xml_traffic_score"),
            },
        })
    return data


def write_jsonl(records: Iterable[Mapping[str, Any]], path: str) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_sharegpt(records: Sequence[Mapping[str, Any]], path: str, dataset_root: str, autodl_image_root: str | None) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(grouped_sharegpt(records, dataset_root, autodl_image_root), handle, ensure_ascii=False, indent=2)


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
        return float(ordered[low] * (1 - weight) + ordered[high] * weight)
    return {"min": min(values), "mean": mean(values), "p50": q(0.5), "p90": q(0.9), "p95": q(0.95), "max": max(values)}


def summarize(
    records: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
    quotas: Mapping[str, float],
    targets: Mapping[str, int],
    image_counts: Mapping[str, int],
    task_image_counts: Mapping[tuple[str, str], int],
) -> dict[str, Any]:
    def counts(items: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
        return dict(sorted(Counter(str(item.get(key) or "unknown") for item in items).items()))

    count_bins = Counter(str(item.get("count_bin") or "unknown") for item in selected if str(item.get("task") or "") == "counting")
    bbox_sizes = Counter()
    for item in selected:
        if str(item.get("task") or "") == "localization":
            if int(item.get("small_bbox_count") or item.get("xml_small_bbox_count") or 0) > 0:
                bbox_sizes["small"] += 1
            elif int(item.get("medium_bbox_count") or item.get("xml_medium_bbox_count") or 0) > 0:
                bbox_sizes["medium"] += 1
            elif int(item.get("large_bbox_count") or item.get("xml_large_bbox_count") or 0) > 0:
                bbox_sizes["large"] += 1
            else:
                bbox_sizes["unknown_or_no_bbox"] += 1
    return {
        "pool_input": args.pool_input,
        "output": args.output,
        "sharegpt_output": args.sharegpt_output,
        "task_quota_file": args.task_quota,
        "task_quota": dict(quotas),
        "task_targets": dict(targets),
        "pool_qa": len(records),
        "selected_qa": len(selected),
        "unique_images": len(image_counts),
        "max_qa_per_image": args.max_qa_per_image,
        "actual_max_qa_per_image": max(image_counts.values()) if image_counts else 0,
        "max_same_task_per_image": args.max_same_task_per_image,
        "actual_max_same_task_per_image": max(task_image_counts.values()) if task_image_counts else 0,
        "task_counts": counts(selected, "task"),
        "scene_counts": counts(selected, "scene"),
        "count_bin_counts": dict(sorted(count_bins.items())),
        "localization_bbox_size_counts": dict(sorted(bbox_sizes.items())),
        "qa_score": describe([float(item.get("qa_score") or 0.0) for item in records]),
        "selected_qa_score": describe([float(item.get("qa_score") or 0.0) for item in selected]),
    }


def write_summary_md(summary: Mapping[str, Any], path: str) -> None:
    lines = [
        "# zhData-Core-XML train16 QA Summary",
        "",
        f"- Pool input: {summary['pool_input']}",
        f"- Output: {summary['output']}",
        f"- ShareGPT output: {summary['sharegpt_output']}",
        f"- Pool QA: {summary['pool_qa']}",
        f"- Selected QA: {summary['selected_qa']}",
        f"- Unique images: {summary['unique_images']}",
        f"- Actual max QA per image: {summary['actual_max_qa_per_image']}",
        "",
        "## Task Counts",
        "",
        "| Task | Target | Count | Quota |",
        "|---|---:|---:|---:|",
    ]
    for task in TASKS:
        lines.append(
            f"| {task} | {summary['task_targets'].get(task, 0)} | "
            f"{summary['task_counts'].get(task, 0)} | {summary['task_quota'].get(task, 0.0):.4f} |"
        )
    write_text(lines, path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    root = LOCAL_OUTPUTS_ROOT
    parser = argparse.ArgumentParser(description="Build zhData-Core-XML train16 QA data.")
    parser.add_argument("--qa-input", default=os.path.join(root, "evidence", "mits_evidence_qa.jsonl"))
    parser.add_argument("--selected-images", default=os.path.join(root, "selection", "images", "selected_images_core15_xml.jsonl"))
    parser.add_argument("--pool-output", default=os.path.join(root, "selection", "qa", "selected_image_core15_xml_qa_pool.jsonl"))
    parser.add_argument("--pool-input", default=os.path.join(root, "selection", "qa", "selected_image_core15_xml_qa_pool.jsonl"))
    parser.add_argument("--task-quota", default=os.path.join(root, "selection", "summaries", "task_quota_core15_xml_3b.json"))
    parser.add_argument("--dataset-root", default=LOCAL_DATASET_ROOT)
    parser.add_argument("--output", default=os.path.join(root, "selection", "qa", "zhdata-core15-xml-train16.jsonl"))
    parser.add_argument("--sharegpt-output", default=os.path.join(root, "selection", "qa", "zhdata-core15-xml-train16_sharegpt_autodl.json"))
    parser.add_argument("--summary-json", default=os.path.join(root, "selection", "summaries", "zhdata-core15-xml-train16_summary.json"))
    parser.add_argument("--summary-md", default=os.path.join(root, "selection", "summaries", "zhdata-core15-xml-train16_summary.md"))
    parser.add_argument("--target-qa", type=int, default=300000)
    parser.add_argument("--max-qa-per-image", type=int, default=16)
    parser.add_argument("--max-same-task-per-image", type=int, default=6)
    parser.add_argument("--autodl-image-root", default=os.path.join(AUTODL_DATASET_ROOT, "images").replace("\\", "/"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-pool-build", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    pool_summary = None
    if not args.skip_pool_build:
        pool_summary = build_core_qa_pool(args)
    selected, summary = select_qas(args)
    if pool_summary:
        summary["pool_build"] = pool_summary
    write_jsonl(selected, args.output)
    write_sharegpt(selected, args.sharegpt_output, args.dataset_root, args.autodl_image_root)
    write_json(summary, args.summary_json)
    write_summary_md(summary, args.summary_md)
    print(json.dumps({
        "selected_qa": summary["selected_qa"],
        "unique_images": summary["unique_images"],
        "output": summary["output"],
        "sharegpt_output": summary["sharegpt_output"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
