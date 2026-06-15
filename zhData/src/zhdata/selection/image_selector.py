"""Final image selection from visual and traffic scores."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

from zhdata.eval.exclusion import build_eval_excluder, is_eval_excluded
from zhdata.utils.io import ensure_parent, read_jsonl, write_json, write_text
from zhdata.utils.paths import LOCAL_DATASET_ROOT, LOCAL_OUTPUTS_ROOT


DEFAULT_WEIGHTS = (0.40, 0.35, 0.25)


def parse_weights(text: str) -> tuple[float, float, float]:
    parts = [float(part.strip()) for part in text.split(",") if part.strip()]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("--weights must contain three comma-separated floats: visual,evidence,difficulty")
    total = sum(parts)
    if total <= 0:
        raise argparse.ArgumentTypeError("--weights must sum to a positive value")
    return tuple(part / total for part in parts)  # type: ignore[return-value]


def final_score(record: Mapping[str, Any], weights: tuple[float, float, float]) -> float:
    visual_w, evidence_w, difficulty_w = weights
    return (
        visual_w * float(record.get("visual_typicality") or 0.0)
        + evidence_w * float(record.get("evidence_score") or 0.0)
        + difficulty_w * float(record.get("difficulty_score") or 0.0)
    )


def group_by_cluster(records: Sequence[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[int(record.get("visual_cluster") or 0)].append(record)
    return groups


def adjust_to_budget(selected: list[dict[str, Any]], leftovers: list[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    if len(selected) > budget:
        return sorted(selected, key=lambda item: float(item["image_score"]), reverse=True)[:budget]
    if len(selected) < budget:
        needed = budget - len(selected)
        selected.extend(sorted(leftovers, key=lambda item: float(item["image_score"]), reverse=True)[:needed])
    return selected


def select_images(args: argparse.Namespace) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    bad_score_records = 0
    for record in read_jsonl(args.input):
        item = dict(record)
        score = final_score(item, args.weights)
        item["image_score"] = round(score, 6)
        item["image_score_weights"] = {
            "visual_typicality": args.weights[0],
            "evidence_score": args.weights[1],
            "difficulty_score": args.weights[2],
        }
        if not (0.0 <= score <= 1.0):
            bad_score_records += 1
        records.append(item)

    budget = args.budget or int(math.floor(len(records) * args.ratio))
    budget = max(0, min(budget, len(records)))
    groups = group_by_cluster(records)
    selected: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []
    cluster_summary: dict[str, dict[str, int]] = {}

    for cluster_id, group in sorted(groups.items()):
        quota = int(round(len(group) * args.ratio))
        if args.min_per_nonempty_cluster and quota == 0 and budget >= len(groups):
            quota = 1
        quota = min(quota, len(group))
        ranked = sorted(group, key=lambda item: float(item["image_score"]), reverse=True)
        chosen = ranked[:quota]
        rest = ranked[quota:]
        selected.extend(chosen)
        leftovers.extend(rest)
        cluster_summary[str(cluster_id)] = {"total": len(group), "quota": quota, "selected": len(chosen)}

    selected = adjust_to_budget(selected, leftovers, budget)
    selected_keys = {str(record.get("original_id") or record.get("image_rel") or record.get("id") or "") for record in selected}
    for record in selected:
        record["selected_by_zhdata"] = True

    eval_overlap = 0
    if args.eval_file:
        excluder = build_eval_excluder([args.eval_file], args.dataset_root)
        eval_overlap = sum(1 for record in selected if is_eval_excluded(record, excluder, args.dataset_root))
        if eval_overlap and not args.allow_eval_overlap:
            raise ValueError(f"Selected images overlap held-out eval set: {eval_overlap}")

    ensure_parent(args.output)
    with open(args.output, "w", encoding="utf-8") as handle:
        for record in sorted(selected, key=lambda item: float(item["image_score"]), reverse=True):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = summarize_selection(
        records=records,
        selected=selected,
        selected_keys=selected_keys,
        budget=budget,
        args=args,
        bad_score_records=bad_score_records,
        eval_overlap=eval_overlap,
        cluster_summary=cluster_summary,
    )
    write_json(summary, args.summary_json)
    write_summary_md(summary, args.summary_md)
    return summary


def summarize_selection(
    *,
    records: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
    selected_keys: set[str],
    budget: int,
    args: argparse.Namespace,
    bad_score_records: int,
    eval_overlap: int,
    cluster_summary: Mapping[str, Mapping[str, int]],
) -> dict[str, Any]:
    selected_scene_counts: Counter[str] = Counter()
    source_scene_counts: Counter[str] = Counter()
    selected_cluster_counts: Counter[int] = Counter()
    source_cluster_counts: Counter[int] = Counter()
    score_values: list[float] = []
    selected_score_values: list[float] = []
    visual_values: list[float] = []
    selected_visual_values: list[float] = []

    for record in records:
        source_scene_counts[str(record.get("scene") or "unknown")] += 1
        source_cluster_counts[int(record.get("visual_cluster") or 0)] += 1
        score_values.append(float(record.get("image_score") or 0.0))
        visual_values.append(float(record.get("visual_typicality") or 0.0))

    for record in selected:
        selected_scene_counts[str(record.get("scene") or "unknown")] += 1
        selected_cluster_counts[int(record.get("visual_cluster") or 0)] += 1
        selected_score_values.append(float(record.get("image_score") or 0.0))
        selected_visual_values.append(float(record.get("visual_typicality") or 0.0))

    return {
        "input": args.input,
        "output": args.output,
        "eval_file": args.eval_file,
        "dataset_root": args.dataset_root,
        "candidate_images": len(records),
        "selected_images": len(selected),
        "unique_selected_keys": len(selected_keys),
        "target_budget": budget,
        "ratio": args.ratio,
        "weights": {
            "visual_typicality": args.weights[0],
            "evidence_score": args.weights[1],
            "difficulty_score": args.weights[2],
        },
        "bad_score_records": bad_score_records,
        "eval_overlap_count": eval_overlap,
        "source_cluster_count": len(source_cluster_counts),
        "selected_cluster_count": len(selected_cluster_counts),
        "source_scene_counts": dict(sorted(source_scene_counts.items())),
        "selected_scene_counts": dict(sorted(selected_scene_counts.items())),
        "image_score": describe(score_values),
        "selected_image_score": describe(selected_score_values),
        "visual_typicality": describe(visual_values),
        "selected_visual_typicality": describe(selected_visual_values),
        "cluster_quota_top20": dict(list(cluster_summary.items())[:20]),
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


def write_summary_md(summary: Mapping[str, Any], path: str) -> None:
    score = summary["selected_image_score"]
    lines = [
        "# zhData 15% Image Selection Summary",
        "",
        f"- Input: {summary['input']}",
        f"- Output: {summary['output']}",
        f"- Candidate images: {summary['candidate_images']}",
        f"- Selected images: {summary['selected_images']}",
        f"- Target budget: {summary['target_budget']}",
        f"- Eval overlap count: {summary['eval_overlap_count']}",
        f"- Source clusters: {summary['source_cluster_count']}",
        f"- Selected clusters: {summary['selected_cluster_count']}",
        "",
        "## Selected Image Score",
        "",
        "| Min | Mean | P50 | P90 | P95 | Max |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {score['min']:.6f} | {score['mean']:.6f} | {score['p50']:.6f} | {score['p90']:.6f} | {score['p95']:.6f} | {score['max']:.6f} |",
        "",
        "## Selected Scene Counts",
        "",
        "| Scene | Count |",
        "|---|---:|",
    ]
    for scene, count in summary["selected_scene_counts"].items():
        lines.append(f"| {scene} | {count} |")
    write_text(lines, path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_input = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "images", "image_visual_typicality.jsonl")
    default_eval = os.path.join(LOCAL_OUTPUTS_ROOT, "eval", "eval-balanced-1750.jsonl")
    default_output = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "images", "selected_images_15pct.jsonl")
    default_summary_json = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "selected_images_15pct_summary.json")
    default_summary_md = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "selected_images_15pct_summary.md")
    parser = argparse.ArgumentParser(description="Select 15% zhData images by cluster quota and image score.")
    parser.add_argument("--input", default=default_input)
    parser.add_argument("--eval-file", default=default_eval)
    parser.add_argument("--dataset-root", default=LOCAL_DATASET_ROOT)
    parser.add_argument("--output", default=default_output)
    parser.add_argument("--summary-json", default=default_summary_json)
    parser.add_argument("--summary-md", default=default_summary_md)
    parser.add_argument("--ratio", type=float, default=0.15)
    parser.add_argument("--budget", type=int, default=0)
    parser.add_argument("--weights", type=parse_weights, default=DEFAULT_WEIGHTS)
    parser.add_argument("--min-per-nonempty-cluster", action="store_true")
    parser.add_argument("--allow-eval-overlap", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = select_images(args)
    print(json.dumps({
        "candidate_images": summary["candidate_images"],
        "selected_images": summary["selected_images"],
        "eval_overlap_count": summary["eval_overlap_count"],
        "output": summary["output"],
        "summary_json": args.summary_json,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

