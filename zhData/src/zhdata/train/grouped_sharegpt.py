"""Export same-image multi-turn ShareGPT data for faster VLM training."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

from zhdata.utils.io import ensure_parent, read_jsonl, write_json, write_text
from zhdata.utils.paths import LOCAL_OUTPUTS_ROOT, image_abs_path

TASK_ORDER = {
    "recognition": 0,
    "counting": 1,
    "localization": 2,
    "reasoning": 3,
    "background": 4,
}

TRAIN_VARIANTS = {
    "train8": 8,
    "train16": 16,
    "train24": 24,
}


def image_group_key(record: Mapping[str, Any]) -> str:
    return str(record.get("selected_image_key") or record.get("original_id") or record.get("image_rel") or "")


def image_path_for(record: Mapping[str, Any], dataset_root: str, autodl_image_root: str | None) -> str:
    image_rel = str(record.get("selected_image_rel") or record.get("image_rel") or "")
    if autodl_image_root:
        return os.path.join(autodl_image_root, image_rel).replace("\\", "/")
    return image_abs_path(dataset_root, image_rel)


def sort_group(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Put grounded/basic tasks before reasoning/background to make each dialogue progress naturally.
    return sorted(
        records,
        key=lambda item: (
            TASK_ORDER.get(str(item.get("task") or ""), 99),
            -float(item.get("qa_score") or 0.0),
            str(item.get("id") or ""),
        ),
    )


def qa_text_chars(record: Mapping[str, Any]) -> int:
    question = str(record.get("question") or "").strip()
    answer = str(record.get("answer") or "").strip()
    return len(question) + len(answer)


def select_group_records(
    records: list[dict[str, Any]],
    max_turns_per_image: int,
    max_conversation_chars: int,
) -> tuple[list[dict[str, Any]], int, int]:
    ordered = sort_group(records)
    selected: list[dict[str, Any]] = []
    used_chars = 0
    skipped_for_char_budget = 0

    for record in ordered:
        if max_turns_per_image > 0 and len(selected) >= max_turns_per_image:
            break
        qa_chars = qa_text_chars(record)
        if max_conversation_chars > 0 and used_chars + qa_chars > max_conversation_chars:
            skipped_for_char_budget += 1
            continue
        selected.append(record)
        used_chars += qa_chars

    return selected, skipped_for_char_budget, used_chars


def load_groups(input_path: str) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in read_jsonl(input_path):
        key = image_group_key(record)
        if key:
            groups[key].append(dict(record))
    return groups


def make_sharegpt_item(group_key: str, records: list[dict[str, Any]], dataset_root: str, autodl_image_root: str | None) -> dict[str, Any]:
    first = records[0]
    conversations: list[dict[str, str]] = []
    task_counts: Counter[str] = Counter()
    qa_ids: list[str] = []
    qa_scores: list[float] = []
    for record in records:
        question = str(record.get("question") or "").strip()
        answer = str(record.get("answer") or "").strip()
        if not question or not answer:
            continue
        conversations.append({"from": "human", "value": question})
        conversations.append({"from": "gpt", "value": answer})
        task_counts[str(record.get("task") or "unknown")] += 1
        qa_ids.append(str(record.get("id") or ""))
        qa_scores.append(float(record.get("qa_score") or 0.0))
    return {
        "id": group_key.replace(":", "_").replace("/", "_"),
        "image": image_path_for(first, dataset_root, autodl_image_root),
        "conversations": conversations,
        "meta": {
            "image_key": group_key,
            "original_id": first.get("selected_original_id") or first.get("original_id"),
            "image_rel": first.get("selected_image_rel") or first.get("image_rel"),
            "scene": first.get("scene"),
            "qa_count": len(conversations) // 2,
            "qa_ids": qa_ids,
            "qa_scores": [round(score, 6) for score in qa_scores],
            "task_counts": dict(sorted(task_counts.items())),
            "mean_qa_score": mean(qa_scores) if qa_scores else 0.0,
            "image_score": first.get("image_score"),
        },
    }


def export_grouped_sharegpt(args: argparse.Namespace) -> dict[str, Any]:
    groups = load_groups(args.input)
    items: list[dict[str, Any]] = []
    dropped_empty = 0
    total_qa = 0
    turns_per_image: list[int] = []
    conversation_chars: list[int] = []
    skipped_for_char_budget = 0
    task_counts: Counter[str] = Counter()
    scene_counts: Counter[str] = Counter()

    for group_key, records in groups.items():
        ordered, skipped, chars_used = select_group_records(
            records,
            args.max_turns_per_image,
            args.max_conversation_chars,
        )
        skipped_for_char_budget += skipped
        item = make_sharegpt_item(group_key, ordered, args.dataset_root, args.autodl_image_root)
        qa_count = int(item["meta"]["qa_count"])
        if qa_count <= 0:
            dropped_empty += 1
            continue
        items.append(item)
        total_qa += qa_count
        turns_per_image.append(qa_count)
        conversation_chars.append(chars_used)
        scene_counts[str(item["meta"].get("scene") or "unknown")] += 1
        for task, count in item["meta"].get("task_counts", {}).items():
            task_counts[str(task)] += int(count)

    if args.sort_by_image_key:
        items.sort(key=lambda item: str(item.get("id") or ""))

    ensure_parent(args.output)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(items, handle, ensure_ascii=False, indent=2)

    summary = {
        "input": args.input,
        "output": args.output,
        "dataset_root": args.dataset_root,
        "autodl_image_root": args.autodl_image_root,
        "train_variant": args.train_variant,
        "max_turns_per_image": args.max_turns_per_image,
        "max_conversation_chars": args.max_conversation_chars,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "source_images": len(groups),
        "grouped_samples": len(items),
        "total_qa_turns": total_qa,
        "estimated_optimizer_steps": int(math.ceil(len(items) / args.gradient_accumulation_steps)) if args.gradient_accumulation_steps > 0 else None,
        "dropped_empty_groups": dropped_empty,
        "skipped_for_char_budget": skipped_for_char_budget,
        "turns_per_image": describe(turns_per_image),
        "conversation_chars": describe(conversation_chars),
        "task_counts": dict(sorted(task_counts.items())),
        "scene_image_counts": dict(sorted(scene_counts.items())),
    }
    write_json(summary, args.summary_json)
    write_summary_md(summary, args.summary_md)
    return summary


def describe(values: Sequence[int]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0}
    ordered = sorted(values)
    return {
        "min": float(min(values)),
        "mean": float(mean(values)),
        "p50": quantile(ordered, 0.50),
        "p90": quantile(ordered, 0.90),
        "p95": quantile(ordered, 0.95),
        "max": float(max(values)),
    }


def quantile(ordered: Sequence[int], q: float) -> float:
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    weight = pos - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def write_summary_md(summary: Mapping[str, Any], path: str) -> None:
    turns = summary["turns_per_image"]
    chars = summary["conversation_chars"]
    lines = [
        "# Grouped ShareGPT Summary",
        "",
        f"- Input: {summary['input']}",
        f"- Output: {summary['output']}",
        f"- Train variant: {summary['train_variant']}",
        f"- Grouped samples: {summary['grouped_samples']}",
        f"- Total QA turns: {summary['total_qa_turns']}",
        f"- Estimated optimizer steps: {summary['estimated_optimizer_steps']} "
        f"(grad accum {summary['gradient_accumulation_steps']})",
        f"- Max turns per image: {summary['max_turns_per_image']}",
        f"- Max conversation chars: {summary['max_conversation_chars']}",
        f"- Dropped empty groups: {summary['dropped_empty_groups']}",
        f"- Skipped for char budget: {summary['skipped_for_char_budget']}",
        "",
        "## Turns Per Image",
        "",
        "| Min | Mean | P50 | P90 | P95 | Max |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {turns['min']:.0f} | {turns['mean']:.2f} | {turns['p50']:.0f} | {turns['p90']:.0f} | {turns['p95']:.0f} | {turns['max']:.0f} |",
        "",
        "## Conversation Chars",
        "",
        "| Min | Mean | P50 | P90 | P95 | Max |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {chars['min']:.0f} | {chars['mean']:.2f} | {chars['p50']:.0f} | {chars['p90']:.0f} | {chars['p95']:.0f} | {chars['max']:.0f} |",
        "",
        "## Task Counts",
        "",
        "| Task | Count |",
        "|---|---:|",
    ]
    for task, count in summary.get("task_counts", {}).items():
        lines.append(f"| {task} | {count} |")
    write_text(lines, path)


def default_output_path(train_variant: str) -> str:
    return os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "qa", f"zhdata15-qascore-{train_variant}_sharegpt_autodl.json")


def default_summary_json_path(train_variant: str) -> str:
    return os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", f"zhdata15-qascore-{train_variant}_summary.json")


def default_summary_md_path(train_variant: str) -> str:
    return os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", f"zhdata15-qascore-{train_variant}_summary.md")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_input = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "qa", "zhdata15-qascore-300k.jsonl")
    parser = argparse.ArgumentParser(description="Group same-image QA records into multi-turn ShareGPT samples.")
    parser.add_argument("--input", default=default_input)
    parser.add_argument("--dataset-root", default=r"D:\Code\PyCode\multi_traffic\src\data\archives\dataset")
    parser.add_argument("--output", default=None)
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--summary-md", default=None)
    parser.add_argument("--autodl-image-root", default="/root/autodl-tmp/data/dataset/images")
    parser.add_argument("--train-variant", choices=sorted(TRAIN_VARIANTS), default="train16")
    parser.add_argument("--max-turns-per-image", type=int, default=None)
    parser.add_argument("--max-conversation-chars", type=int, default=12000)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--sort-by-image-key", action="store_true")
    args = parser.parse_args(argv)
    if args.max_turns_per_image is None:
        args.max_turns_per_image = TRAIN_VARIANTS[args.train_variant]
    if args.output is None:
        args.output = default_output_path(args.train_variant)
    if args.summary_json is None:
        args.summary_json = default_summary_json_path(args.train_variant)
    if args.summary_md is None:
        args.summary_md = default_summary_md_path(args.train_variant)
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = export_grouped_sharegpt(args)
    print(json.dumps({
        "grouped_samples": summary["grouped_samples"],
        "total_qa_turns": summary["total_qa_turns"],
        "output": summary["output"],
        "summary_json": args.summary_json,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
