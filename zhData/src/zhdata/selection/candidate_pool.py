"""Build the image candidate pool after held-out eval exclusion."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from zhdata.eval.exclusion import build_eval_excluder, excluder_summary, is_eval_excluded
from zhdata.utils.io import ensure_parent, read_jsonl, write_json, write_jsonl, write_text
from zhdata.utils.paths import LOCAL_DATASET_ROOT, LOCAL_OUTPUTS_ROOT


def summarize_candidates(
    records: Sequence[Mapping[str, Any]],
    *,
    image_input: str,
    eval_paths: Sequence[str],
    dataset_root: str,
    total_images: int,
    excluded_by_eval: int,
    missing_images: int,
    excluder: Mapping[str, Any],
) -> dict[str, Any]:
    scene_counts: Counter[str] = Counter()
    shard_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    object_counts: Counter[str] = Counter()
    qa_total = 0
    counting_positive_images = 0
    localization_positive_images = 0

    for record in records:
        scene_counts[str(record.get("scene") or "unknown")] += 1
        shard_counts[str(record.get("shard") or "unknown")] += 1
        qa_total += int(record.get("qa_count") or 0)
        if int(record.get("counting_positive_qa") or 0) > 0:
            counting_positive_images += 1
        if int(record.get("localization_positive_qa") or 0) > 0:
            localization_positive_images += 1
        for task in record.get("task_tags") or []:
            task_counts[str(task)] += 1
        for obj in record.get("object_classes") or []:
            object_counts[str(obj)] += 1

    return {
        "image_input": image_input,
        "eval_paths": list(eval_paths),
        "dataset_root": dataset_root,
        "total_images": total_images,
        "candidate_images": len(records),
        "excluded_by_eval": excluded_by_eval,
        "missing_images": missing_images,
        "candidate_ratio_after_eval": len(records) / total_images if total_images else 0.0,
        "qa_total_in_candidates": qa_total,
        "avg_qa_per_candidate_image": qa_total / len(records) if records else 0.0,
        "counting_positive_images": counting_positive_images,
        "localization_positive_images": localization_positive_images,
        "eval_excluder": excluder_summary(excluder),
        "scene_counts": dict(sorted(scene_counts.items())),
        "shard_counts": dict(sorted(shard_counts.items())),
        "task_tag_image_counts": dict(sorted(task_counts.items())),
        "object_image_counts_top50": dict(object_counts.most_common(50)),
    }


def write_summary_md(summary: Mapping[str, Any], path: str) -> None:
    lines = [
        "# Candidate Image Pool Summary",
        "",
        f"- Image input: {summary['image_input']}",
        f"- Dataset root: {summary['dataset_root']}",
        f"- Total images: {summary['total_images']}",
        f"- Candidate images: {summary['candidate_images']}",
        f"- Excluded by eval: {summary['excluded_by_eval']}",
        f"- Missing images: {summary['missing_images']}",
        f"- QA total in candidates: {summary['qa_total_in_candidates']}",
        f"- Avg QA per candidate image: {summary['avg_qa_per_candidate_image']:.4f}",
        f"- Eval records read: {summary['eval_excluder']['records_read']}",
        f"- Eval image keys: {summary['eval_excluder']['image_keys']}",
        f"- Eval original ids: {summary['eval_excluder']['original_ids']}",
        "",
    ]
    for title, key in [
        ("Scene Counts", "scene_counts"),
        ("Shard Counts", "shard_counts"),
        ("Task Tag Image Counts", "task_tag_image_counts"),
        ("Top Object Image Counts", "object_image_counts_top50"),
    ]:
        lines.extend([f"## {title}", "", "| Key | Count |", "|---|---:|"])
        for name, count in summary.get(key, {}).items():
            lines.append(f"| {name} | {count} |")
        lines.append("")
    write_text(lines, path)


def build_candidate_pool(args: argparse.Namespace) -> tuple[int, int, dict[str, Any]]:
    excluder = build_eval_excluder(args.eval, args.dataset_root)
    total_images = 0
    excluded_by_eval = 0
    missing_images = 0
    candidates: list[dict[str, Any]] = []
    image_root = os.path.join(args.dataset_root, "images")

    for record in read_jsonl(args.image_input):
        total_images += 1
        if args.limit and total_images > args.limit:
            break
        if is_eval_excluded(record, excluder, args.dataset_root):
            excluded_by_eval += 1
            continue
        image_rel = str(record.get("image_rel") or "")
        if args.skip_missing_images and image_rel and not os.path.exists(os.path.join(image_root, image_rel)):
            missing_images += 1
            continue
        candidates.append(dict(record))

    write_jsonl(candidates, args.output)
    summary = summarize_candidates(
        candidates,
        image_input=args.image_input,
        eval_paths=args.eval,
        dataset_root=args.dataset_root,
        total_images=total_images,
        excluded_by_eval=excluded_by_eval,
        missing_images=missing_images,
        excluder=excluder,
    )
    write_json(summary, args.summary_json)
    write_summary_md(summary, args.summary_md)
    return len(candidates), excluded_by_eval, summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_image_input = os.path.join(LOCAL_OUTPUTS_ROOT, "evidence", "mits_evidence_index.jsonl")
    default_eval = os.path.join(LOCAL_OUTPUTS_ROOT, "eval", "eval-balanced-1750.jsonl")
    default_output = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "images", "candidate_pool.jsonl")
    default_summary_json = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "candidate_pool_summary.json")
    default_summary_md = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "candidate_pool_summary.md")
    parser = argparse.ArgumentParser(description="Build zhData image candidate pool after excluding held-out eval images.")
    parser.add_argument("--image-input", default=default_image_input, help="Image-level evidence JSONL.")
    parser.add_argument("--eval", action="append", default=None, help="Eval JSON/JSONL to exclude. Repeatable.")
    parser.add_argument("--dataset-root", default=LOCAL_DATASET_ROOT)
    parser.add_argument("--output", default=default_output)
    parser.add_argument("--summary-json", default=default_summary_json)
    parser.add_argument("--summary-md", default=default_summary_md)
    parser.add_argument("--skip-missing-images", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Optional image-record scan limit for smoke tests. 0 means no limit.")
    args = parser.parse_args(argv)
    if not args.eval:
        args.eval = [default_eval]
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    ensure_parent(args.output)
    ensure_parent(args.summary_json)
    ensure_parent(args.summary_md)
    candidates, excluded, summary = build_candidate_pool(args)
    print(json.dumps({
        "candidate_images": candidates,
        "excluded_by_eval": excluded,
        "total_images": summary["total_images"],
        "summary_json": args.summary_json,
        "summary_md": args.summary_md,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()