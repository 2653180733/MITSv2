"""QA-level selection for zhData after image-level filtering."""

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

from zhdata.data.identity import canonical_image_key, normalize_key
from zhdata.eval.exclusion import build_eval_excluder, is_eval_excluded
from zhdata.utils.io import ensure_parent, read_jsonl, write_json, write_text
from zhdata.utils.paths import LOCAL_DATASET_ROOT, LOCAL_OUTPUTS_ROOT, image_abs_path

TASK_VALUES = {
    "reasoning": 1.00,
    "localization": 0.95,
    "counting": 0.90,
    "recognition": 0.80,
    "background": 0.65,
}

TASK_QUOTAS = {
    "reasoning": 0.25,
    "localization": 0.22,
    "counting": 0.22,
    "recognition": 0.21,
    "background": 0.10,
}

HARD_SCENES = {"accident", "construction", "firesmoke", "jam"}
NUMBER_WORDS = {
    "zero",
    "none",
    "no",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
}


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def safe_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def identity_key(record: Mapping[str, Any], dataset_root: str | None = None) -> str:
    original_id = normalize_key(record.get("original_id"))
    if original_id:
        return f"original:{original_id}"
    image_root = os.path.join(dataset_root, "images") if dataset_root else None
    image_key = canonical_image_key(record.get("image_rel") or record.get("image"), image_root=image_root)
    return f"image:{image_key}" if image_key else ""


def load_selected_images(path: str, dataset_root: str) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(path):
        key = identity_key(record, dataset_root)
        if key:
            selected[key] = dict(record)
        image_key = canonical_image_key(record.get("image_rel") or record.get("image"), image_root=os.path.join(dataset_root, "images"))
        if image_key:
            selected[f"image:{image_key}"] = dict(record)
        original_id = normalize_key(record.get("original_id"))
        if original_id:
            selected[f"original:{original_id}"] = dict(record)
    return selected


def count_jsonl_records(path: str) -> int:
    return sum(1 for _ in read_jsonl(path))


def find_selected_image(qa_record: Mapping[str, Any], selected: Mapping[str, Mapping[str, Any]], dataset_root: str) -> Mapping[str, Any] | None:
    keys = [
        identity_key(qa_record, dataset_root),
        f"original:{normalize_key(qa_record.get('original_id'))}",
        f"image:{canonical_image_key(qa_record.get('image_rel') or qa_record.get('image'), image_root=os.path.join(dataset_root, 'images'))}",
    ]
    for key in keys:
        if key and key in selected:
            return selected[key]
    return None


def merge_image_scores(qa_record: Mapping[str, Any], image_record: Mapping[str, Any]) -> dict[str, Any]:
    item = dict(qa_record)
    selected_key = identity_key(image_record)
    item["image_score"] = float(image_record.get("image_score") or 0.0)
    item["visual_typicality"] = float(image_record.get("visual_typicality") or 0.0)
    item["visual_cluster"] = image_record.get("visual_cluster")
    item["evidence_score"] = float(image_record.get("evidence_score") or 0.0)
    item["difficulty_score"] = float(image_record.get("difficulty_score") or 0.0)
    item["selected_image_key"] = selected_key
    item["selected_original_id"] = image_record.get("original_id")
    item["selected_image_rel"] = image_record.get("image_rel")
    return item


def build_selected_qa_pool(args: argparse.Namespace) -> dict[str, Any]:
    selected = load_selected_images(args.selected_images, args.dataset_root)
    selected_image_records = count_jsonl_records(args.selected_images)
    ensure_parent(args.output)
    total_qa = 0
    kept_qa = 0
    missing_image_match = 0
    selected_image_keys: set[str] = set()
    task_counts: Counter[str] = Counter()
    scene_counts: Counter[str] = Counter()
    scene_task_counts: Counter[str] = Counter()
    count_bins: Counter[str] = Counter()
    no_object = 0
    bbox_positive = 0

    with open(args.output, "w", encoding="utf-8") as handle:
        for record in read_jsonl(args.qa_input):
            total_qa += 1
            if args.limit and total_qa > args.limit:
                break
            image_record = find_selected_image(record, selected, args.dataset_root)
            if image_record is None:
                missing_image_match += 1
                continue
            item = merge_image_scores(record, image_record)
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            kept_qa += 1
            selected_image_keys.add(str(item.get("selected_image_key") or identity_key(item, args.dataset_root)))
            task = str(item.get("task") or "unknown")
            scene = str(item.get("scene") or "unknown")
            task_counts[task] += 1
            scene_counts[scene] += 1
            scene_task_counts[f"{scene}|{task}"] += 1
            count_bins[str(item.get("count_bin"))] += 1
            if bool(item.get("no_object_answer")):
                no_object += 1
            if safe_int(item.get("bbox_count")) > 0:
                bbox_positive += 1

    summary = {
        "qa_input": args.qa_input,
        "selected_images": args.selected_images,
        "output": args.output,
        "dataset_root": args.dataset_root,
        "total_qa_scanned": total_qa,
        "kept_qa": kept_qa,
        "selected_image_records": selected_image_records,
        "selected_image_identity_keys": len(selected),
        "unique_images_in_pool": len(selected_image_keys),
        "missing_image_match": missing_image_match,
        "task_counts": dict(sorted(task_counts.items())),
        "scene_counts": dict(sorted(scene_counts.items())),
        "scene_task_counts": dict(sorted(scene_task_counts.items())),
        "count_bin_counts": dict(sorted(count_bins.items())),
        "no_object_answer_qa": no_object,
        "bbox_positive_qa": bbox_positive,
    }
    write_json(summary, args.summary_json)
    write_pool_summary_md(summary, args.summary_md)
    return summary


def positive_evidence(record: Mapping[str, Any]) -> float:
    object_classes = {str(item) for item in (record.get("object_classes") or [])}
    positive_labels = {str(item) for item in (record.get("positive_labels") or [])}
    not_no_object = 0.0 if bool(record.get("no_object_answer")) else 1.0
    positive_object_match = 1.0 if object_classes & positive_labels else 0.0
    count_positive = 1.0 if safe_int(record.get("gt_count")) > 0 or str(record.get("count_bin")) not in {"", "0", "None", "none"} else 0.0
    bbox_positive = 1.0 if safe_int(record.get("bbox_count")) > 0 else 0.0
    return clamp01(0.40 * not_no_object + 0.25 * positive_object_match + 0.20 * count_positive + 0.15 * bbox_positive)


def count_difficulty(record: Mapping[str, Any]) -> float:
    count_bin = str(record.get("count_bin") or "")
    if count_bin == "4+":
        return 1.0
    if count_bin in {"2-3", "2", "3"}:
        return 0.7
    if count_bin == "1":
        return 0.4
    return 0.0


def difficulty_evidence(record: Mapping[str, Any]) -> float:
    object_count = len(record.get("object_classes") or [])
    return clamp01(
        0.30 * count_difficulty(record)
        + 0.25 * (1.0 if safe_int(record.get("bbox_count")) > 0 else 0.0)
        + 0.20 * min(object_count / 3.0, 1.0)
        + 0.15 * (1.0 if str(record.get("scene") or "") in HARD_SCENES else 0.0)
        + 0.10 * (1.0 if str(record.get("task") or "") == "reasoning" else 0.0)
    )


def answer_quality(record: Mapping[str, Any]) -> float:
    question = str(record.get("question") or "").strip()
    answer = str(record.get("answer") or "").strip()
    if not question or not answer:
        return 0.0
    words = re.findall(r"[A-Za-z0-9_+-]+", answer.lower())
    word_count = len(words)
    non_empty = 1.0
    if 3 <= word_count <= 40:
        length_quality = 1.0
    elif 1 <= word_count < 3:
        length_quality = 0.5
    elif 40 < word_count <= 80:
        length_quality = 0.6
    else:
        length_quality = 0.2

    task = str(record.get("task") or "")
    answer_text = answer.lower()
    if task == "counting":
        consistency = 1.0 if re.search(r"\d+", answer_text) or any(word in words for word in NUMBER_WORDS) else 0.3
    elif task == "localization":
        consistency = 0.3 if answer_text in {"yes", "no", "yes.", "no."} else 1.0
    elif task == "recognition":
        consistency = 1.0 if any(token in answer_text for token in ["yes", "no", "there is", "there are"]) else 0.7
    elif task == "reasoning":
        consistency = 1.0 if word_count >= 5 else 0.5
    else:
        consistency = 0.8

    non_degenerate = 0.0 if answer.lower() == question.lower() else 1.0
    if not re.search(r"[A-Za-z0-9]", answer):
        non_degenerate = 0.0
    return clamp01(0.35 * non_empty + 0.25 * length_quality + 0.20 * consistency + 0.20 * non_degenerate)


def normalize_dedup_text(value: Any) -> str:
    text = str(value or "").lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9 ]+", "", text)
    return text.strip()


def qa_score(record: Mapping[str, Any]) -> tuple[float, dict[str, float]]:
    components = {
        "image_score": clamp01(float(record.get("image_score") or 0.0)),
        "task_value": clamp01(TASK_VALUES.get(str(record.get("task") or ""), 0.5)),
        "positive_evidence": positive_evidence(record),
        "difficulty_evidence": difficulty_evidence(record),
        "answer_quality": answer_quality(record),
    }
    score = (
        0.30 * components["image_score"]
        + 0.25 * components["task_value"]
        + 0.20 * components["positive_evidence"]
        + 0.15 * components["difficulty_evidence"]
        + 0.10 * components["answer_quality"]
    )
    return round(clamp01(score), 6), components


def score_pool_records(pool_path: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for record in read_jsonl(pool_path):
        item = dict(record)
        score, components = qa_score(item)
        item["qa_score"] = score
        item["qa_score_components"] = {key: round(value, 6) for key, value in components.items()}
        records.append(item)
    return records


def task_targets(target_qa: int) -> dict[str, int]:
    targets = {task: int(math.floor(target_qa * ratio)) for task, ratio in TASK_QUOTAS.items()}
    remainder = target_qa - sum(targets.values())
    for task in ["reasoning", "localization", "counting", "recognition", "background"]:
        if remainder <= 0:
            break
        targets[task] += 1
        remainder -= 1
    return targets


def can_take(record: Mapping[str, Any], image_counts: Mapping[str, int], max_qa_per_image: int, dataset_root: str) -> bool:
    key = str(record.get("selected_image_key") or identity_key(record, dataset_root))
    return image_counts.get(key, 0) < max_qa_per_image


def select_qas(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records = score_pool_records(args.pool_input)
    total_target = min(args.target_qa, len(records))
    targets = task_targets(total_target)
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    selected_qa_pairs: set[tuple[str, str, str]] = set()
    answer_counts: Counter[tuple[str, str]] = Counter()
    image_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_task[str(record.get("task") or "unknown")].append(record)
    for task in by_task:
        by_task[task].sort(key=lambda item: float(item.get("qa_score") or 0.0), reverse=True)

    def take(record: dict[str, Any]) -> bool:
        record_id = str(record.get("id") or "")
        if record_id in selected_ids:
            return False
        image_key = str(record.get("selected_image_key") or identity_key(record, args.dataset_root))
        question_key = normalize_dedup_text(record.get("question"))
        answer_key = normalize_dedup_text(record.get("answer"))
        pair_key = (image_key, question_key, answer_key)
        answer_count_key = (image_key, answer_key)
        if args.dedup_exact_qa and pair_key in selected_qa_pairs:
            return False
        if args.max_same_answer_per_image and answer_counts[answer_count_key] >= args.max_same_answer_per_image:
            return False
        if not can_take(record, image_counts, args.max_qa_per_image, args.dataset_root):
            return False
        selected.append(record)
        selected_ids.add(record_id)
        selected_qa_pairs.add(pair_key)
        answer_counts[answer_count_key] += 1
        image_counts[image_key] += 1
        task_counts[str(record.get("task") or "unknown")] += 1
        return True

    for task, quota in targets.items():
        for record in by_task.get(task, []):
            if task_counts[task] >= quota:
                break
            take(record)

    ordered_all = sorted(records, key=lambda item: float(item.get("qa_score") or 0.0), reverse=True)
    for record in ordered_all:
        if len(selected) >= total_target:
            break
        take(record)

    summary = summarize_qas(records, selected, args, targets, image_counts, answer_counts)
    return selected, summary


def summarize_qas(
    records: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
    targets: Mapping[str, int],
    image_counts: Mapping[str, int],
    answer_counts: Mapping[tuple[str, str], int],
) -> dict[str, Any]:
    def counts(items: Iterable[Mapping[str, Any]], key: str) -> dict[str, int]:
        counter: Counter[str] = Counter(str(item.get(key) or "unknown") for item in items)
        return dict(sorted(counter.items()))

    selected_scores = [float(record.get("qa_score") or 0.0) for record in selected]
    all_scores = [float(record.get("qa_score") or 0.0) for record in records]
    return {
        "pool_input": args.pool_input,
        "output": args.output,
        "sharegpt_output": args.sharegpt_output if args.write_sharegpt else None,
        "dataset_root": args.dataset_root,
        "target_qa": args.target_qa,
        "selected_qa": len(selected),
        "pool_qa": len(records),
        "unique_images": len(image_counts),
        "max_qa_per_image": args.max_qa_per_image,
        "actual_max_qa_per_image": max(image_counts.values()) if image_counts else 0,
        "dedup_exact_qa": args.dedup_exact_qa,
        "max_same_answer_per_image": args.max_same_answer_per_image,
        "actual_max_same_answer_per_image": max(answer_counts.values()) if answer_counts else 0,
        "task_targets": dict(targets),
        "task_counts": counts(selected, "task"),
        "scene_counts": counts(selected, "scene"),
        "field_counts": counts(selected, "field"),
        "count_bin_counts": counts(selected, "count_bin"),
        "qa_score": describe(all_scores),
        "selected_qa_score": describe(selected_scores),
    }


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


def to_sharegpt(record: Mapping[str, Any], dataset_root: str, autodl_image_root: str | None = None) -> dict[str, Any]:
    image_rel = str(record.get("image_rel") or "")
    image_path = os.path.join(autodl_image_root, image_rel).replace("\\", "/") if autodl_image_root else image_abs_path(dataset_root, image_rel)
    return {
        "id": str(record.get("id") or ""),
        "image": image_path,
        "conversations": [
            {"from": "human", "value": str(record.get("question") or "")},
            {"from": "gpt", "value": str(record.get("answer") or "")},
        ],
        "meta": {
            "scene": record.get("scene"),
            "task": record.get("task"),
            "field": record.get("field"),
            "image_rel": image_rel,
            "qa_score": record.get("qa_score"),
            "image_score": record.get("image_score"),
        },
    }


def write_records(records: Sequence[Mapping[str, Any]], path: str) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_sharegpt(records: Sequence[Mapping[str, Any]], path: str, dataset_root: str, autodl_image_root: str | None) -> None:
    ensure_parent(path)
    data = [to_sharegpt(record, dataset_root, autodl_image_root) for record in records]
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def write_pool_summary_md(summary: Mapping[str, Any], path: str) -> None:
    lines = [
        "# Selected Image QA Pool Summary",
        "",
        f"- QA input: {summary['qa_input']}",
        f"- Selected images: {summary['selected_images']}",
        f"- Output: {summary['output']}",
        f"- Total QA scanned: {summary['total_qa_scanned']}",
        f"- Kept QA: {summary['kept_qa']}",
        f"- Unique images in pool: {summary['unique_images_in_pool']}",
        f"- Missing image match: {summary['missing_image_match']}",
        "",
        "## Task Counts",
        "",
        "| Task | Count |",
        "|---|---:|",
    ]
    for task, count in summary.get("task_counts", {}).items():
        lines.append(f"| {task} | {count} |")
    write_text(lines, path)


def write_selection_summary_md(summary: Mapping[str, Any], path: str) -> None:
    score = summary["selected_qa_score"]
    lines = [
        "# zhData QA Selection Summary",
        "",
        f"- Pool input: {summary['pool_input']}",
        f"- Output: {summary['output']}",
        f"- ShareGPT output: {summary['sharegpt_output']}",
        f"- Pool QA: {summary['pool_qa']}",
        f"- Selected QA: {summary['selected_qa']}",
        f"- Unique images: {summary['unique_images']}",
        f"- Max QA per image: {summary['actual_max_qa_per_image']}",
        "",
        "## Selected QA Score",
        "",
        "| Min | Mean | P50 | P90 | P95 | Max |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {score['min']:.6f} | {score['mean']:.6f} | {score['p50']:.6f} | {score['p90']:.6f} | {score['p95']:.6f} | {score['max']:.6f} |",
        "",
        "## Task Counts",
        "",
        "| Task | Count |",
        "|---|---:|",
    ]
    for task, count in summary.get("task_counts", {}).items():
        lines.append(f"| {task} | {count} |")
    write_text(lines, path)


def build_pool_parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_qa_input = os.path.join(LOCAL_OUTPUTS_ROOT, "evidence", "mits_evidence_qa.jsonl")
    default_selected = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "images", "selected_images_15pct.jsonl")
    default_output = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "qa", "selected_image_qa_pool.jsonl")
    default_summary_json = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "selected_image_qa_pool_summary.json")
    default_summary_md = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "selected_image_qa_pool_summary.md")
    parser = argparse.ArgumentParser(description="Build QA pool restricted to selected zhData images.")
    parser.add_argument("--qa-input", default=default_qa_input)
    parser.add_argument("--selected-images", default=default_selected)
    parser.add_argument("--dataset-root", default=LOCAL_DATASET_ROOT)
    parser.add_argument("--output", default=default_output)
    parser.add_argument("--summary-json", default=default_summary_json)
    parser.add_argument("--summary-md", default=default_summary_md)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args(argv)


def select_parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_pool = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "qa", "selected_image_qa_pool.jsonl")
    default_output = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "qa", "zhdata15-qascore-300k.jsonl")
    default_sharegpt = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "qa", "zhdata15-qascore-300k_sharegpt.json")
    default_summary_json = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "zhdata15-qascore-300k_summary.json")
    default_summary_md = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "zhdata15-qascore-300k_summary.md")
    parser = argparse.ArgumentParser(description="Select QA records from selected-image QA pool with QAScore.")
    parser.add_argument("--pool-input", default=default_pool)
    parser.add_argument("--dataset-root", default=LOCAL_DATASET_ROOT)
    parser.add_argument("--output", default=default_output)
    parser.add_argument("--sharegpt-output", default=default_sharegpt)
    parser.add_argument("--summary-json", default=default_summary_json)
    parser.add_argument("--summary-md", default=default_summary_md)
    parser.add_argument("--target-qa", type=int, default=300000)
    parser.add_argument("--max-qa-per-image", type=int, default=16)
    parser.add_argument("--max-same-answer-per-image", type=int, default=2)
    parser.add_argument("--dedup-exact-qa", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--write-sharegpt", action="store_true")
    parser.add_argument("--autodl-image-root", default=None)
    return parser.parse_args(argv)


def build_pool_main(argv: Sequence[str] | None = None) -> None:
    args = build_pool_parse_args(argv)
    summary = build_selected_qa_pool(args)
    print(json.dumps({
        "kept_qa": summary["kept_qa"],
        "unique_images_in_pool": summary["unique_images_in_pool"],
        "output": summary["output"],
        "summary_json": args.summary_json,
    }, ensure_ascii=False, indent=2))


def select_main(argv: Sequence[str] | None = None) -> None:
    args = select_parse_args(argv)
    selected, summary = select_qas(args)
    write_records(selected, args.output)
    if args.write_sharegpt:
        write_sharegpt(selected, args.sharegpt_output, args.dataset_root, args.autodl_image_root)
    write_json(summary, args.summary_json)
    write_selection_summary_md(summary, args.summary_md)
    print(json.dumps({
        "pool_qa": summary["pool_qa"],
        "selected_qa": summary["selected_qa"],
        "unique_images": summary["unique_images"],
        "output": summary["output"],
        "sharegpt_output": summary["sharegpt_output"],
    }, ensure_ascii=False, indent=2))
