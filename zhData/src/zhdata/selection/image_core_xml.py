"""Traffic-aware Core-XML image selection."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

from zhdata.eval.exclusion import build_eval_excluder, is_eval_excluded
from zhdata.utils.io import ensure_parent, read_jsonl, write_json, write_text
from zhdata.utils.paths import LOCAL_DATASET_ROOT, LOCAL_OUTPUTS_ROOT


DEFAULT_WEIGHTS = {
    "visual_diversity": 0.25,
    "visual_typicality": 0.20,
    "qa_evidence": 0.20,
    "xml_traffic_score": 0.20,
    "scene_rarity": 0.10,
    "condition_coverage": 0.05,
}

CONDITION_TERMS = {
    "rain",
    "snow",
    "fog",
    "dust",
    "night",
    "dark",
    "smoke",
    "fire",
    "wet",
    "low visibility",
}


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def parse_weights(text: str | None) -> dict[str, float]:
    if not text:
        return dict(DEFAULT_WEIGHTS)
    weights = dict(DEFAULT_WEIGHTS)
    for part in text.split(","):
        if not part.strip():
            continue
        key, value = part.split("=", 1)
        key = key.strip()
        if key not in weights:
            raise argparse.ArgumentTypeError(f"Unknown weight key: {key}")
        weights[key] = float(value)
    total = sum(weights.values())
    if total <= 0:
        raise argparse.ArgumentTypeError("weights must sum to a positive value")
    return {key: value / total for key, value in weights.items()}


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(ordered[low])
    weight = pos - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def describe(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0}
    ordered = sorted(values)
    return {
        "min": min(values),
        "mean": mean(values),
        "p50": percentile(ordered, 0.50),
        "p90": percentile(ordered, 0.90),
        "p95": percentile(ordered, 0.95),
        "max": max(values),
    }


def video_key(record: Mapping[str, Any]) -> str:
    image_rel = str(record.get("image_rel") or record.get("image") or "").replace("\\", "/")
    stem = os.path.splitext(os.path.basename(image_rel))[0]
    match = re.match(r"(.+)_\d+$", stem)
    if match:
        stem = match.group(1)
    scene = str(record.get("scene") or "unknown")
    split = image_rel.split("/")[0] if "/" in image_rel else ""
    return f"{split}|{scene}|{stem}"


def visual_diversity(record: Mapping[str, Any], cluster_sizes: Mapping[int, int]) -> float:
    cluster = int(record.get("visual_cluster") or 0)
    size = max(cluster_sizes.get(cluster, 1), 1)
    return clamp01(1.0 / math.sqrt(size) * math.sqrt(max(cluster_sizes.values() or [1])))


def condition_coverage(record: Mapping[str, Any]) -> float:
    haystack = " ".join(
        str(record.get(key) or "").lower()
        for key in ["scene", "weather_type", "time_type", "image_rel", "positive_labels"]
    )
    return 1.0 if any(term in haystack for term in CONDITION_TERMS) else 0.0


def scene_rarity(record: Mapping[str, Any], scene_counts: Mapping[str, int], total: int) -> float:
    scene = str(record.get("scene") or "unknown")
    freq = scene_counts.get(scene, 0) / max(total, 1)
    if freq <= 0:
        return 0.0
    return clamp01(1.0 - (freq / max(scene_counts.values() or [1]) * max(total, 1)))


def compute_scores(records: list[dict[str, Any]], weights: Mapping[str, float], redundancy_lambda: float) -> None:
    cluster_counts = Counter(int(record.get("visual_cluster") or 0) for record in records)
    scene_counts = Counter(str(record.get("scene") or "unknown") for record in records)
    total = len(records)
    video_seen: Counter[str] = Counter()

    for record in records:
        components = {
            "visual_diversity": visual_diversity(record, cluster_counts),
            "visual_typicality": clamp01(float(record.get("visual_typicality") or 0.0)),
            "qa_evidence": clamp01(float(record.get("evidence_score") or 0.0)),
            "xml_traffic_score": clamp01(float(record.get("xml_traffic_score") or 0.0)),
            "scene_rarity": scene_rarity(record, scene_counts, total),
            "condition_coverage": condition_coverage(record),
        }
        key = video_key(record)
        redundancy = clamp01(video_seen[key] / 10.0)
        video_seen[key] += 1
        score = sum(weights[name] * components[name] for name in weights) - redundancy_lambda * redundancy
        record["image_core_score_components"] = {name: round(value, 6) for name, value in components.items()}
        record["redundancy_penalty"] = round(redundancy, 6)
        record["image_core_score"] = round(clamp01(score), 6)
        record["image_score"] = record["image_core_score"]
        record["image_core_score_weights"] = dict(weights)


def group_by_cluster(records: Sequence[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[int(record.get("visual_cluster") or 0)].append(record)
    return groups


def adjust_to_budget(selected: list[dict[str, Any]], leftovers: list[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    if len(selected) > budget:
        return sorted(selected, key=lambda item: float(item["image_core_score"]), reverse=True)[:budget]
    if len(selected) < budget:
        selected.extend(sorted(leftovers, key=lambda item: float(item["image_core_score"]), reverse=True)[: budget - len(selected)])
    return selected


def select_core_images(args: argparse.Namespace) -> dict[str, Any]:
    weights = parse_weights(args.weights)
    records = [dict(record) for record in read_jsonl(args.input)]
    compute_scores(records, weights, args.redundancy_lambda)
    budget = args.budget or int(math.floor(len(records) * args.ratio))
    budget = max(0, min(budget, len(records)))

    selected: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []
    cluster_summary: dict[str, dict[str, int]] = {}
    for cluster_id, group in sorted(group_by_cluster(records).items()):
        quota = int(round(len(group) * args.ratio))
        if args.min_per_nonempty_cluster and quota == 0 and budget >= len(group):
            quota = 1
        quota = min(quota, len(group))
        ranked = sorted(group, key=lambda item: float(item["image_core_score"]), reverse=True)
        selected.extend(ranked[:quota])
        leftovers.extend(ranked[quota:])
        cluster_summary[str(cluster_id)] = {"total": len(group), "quota": quota, "selected": quota}
    selected = adjust_to_budget(selected, leftovers, budget)

    eval_overlap = 0
    if args.eval_file:
        excluder = build_eval_excluder([args.eval_file], args.dataset_root)
        eval_overlap = sum(1 for record in selected if is_eval_excluded(record, excluder, args.dataset_root))
        if eval_overlap and not args.allow_eval_overlap:
            raise ValueError(f"Selected images overlap held-out eval set: {eval_overlap}")

    for record in selected:
        record["selected_by_zhdata_core_xml"] = True

    ensure_parent(args.output)
    with open(args.output, "w", encoding="utf-8") as handle:
        for record in sorted(selected, key=lambda item: float(item["image_core_score"]), reverse=True):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = summarize(records, selected, args, weights, budget, eval_overlap, cluster_summary)
    write_json(summary, args.summary_json)
    write_summary_md(summary, args.summary_md)
    return summary


def summarize(
    records: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
    weights: Mapping[str, float],
    budget: int,
    eval_overlap: int,
    cluster_summary: Mapping[str, Mapping[str, int]],
) -> dict[str, Any]:
    def counts(items: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
        return dict(sorted(Counter(str(item.get(key) or "unknown") for item in items).items()))

    selected_clusters = Counter(int(record.get("visual_cluster") or 0) for record in selected)
    source_clusters = Counter(int(record.get("visual_cluster") or 0) for record in records)
    bbox_sizes = Counter()
    object_classes = Counter()
    for record in selected:
        bbox_sizes["small"] += int(record.get("small_bbox_count") or 0)
        bbox_sizes["medium"] += int(record.get("medium_bbox_count") or 0)
        bbox_sizes["large"] += int(record.get("large_bbox_count") or 0)
        object_classes.update(str(name) for name in (record.get("object_classes") or []))

    return {
        "input": args.input,
        "output": args.output,
        "eval_file": args.eval_file,
        "dataset_root": args.dataset_root,
        "candidate_images": len(records),
        "selected_images": len(selected),
        "target_budget": budget,
        "ratio": args.ratio,
        "weights": dict(weights),
        "redundancy_lambda": args.redundancy_lambda,
        "eval_overlap_count": eval_overlap,
        "source_cluster_count": len(source_clusters),
        "selected_cluster_count": len(selected_clusters),
        "source_scene_counts": counts(records, "scene"),
        "selected_scene_counts": counts(selected, "scene"),
        "xml_has_rate_selected": round(sum(1 for r in selected if r.get("has_xml")) / len(selected), 6) if selected else 0.0,
        "selected_bbox_size_counts": dict(sorted(bbox_sizes.items())),
        "selected_top_object_classes": dict(object_classes.most_common(30)),
        "image_core_score": describe([float(r.get("image_core_score") or 0.0) for r in records]),
        "selected_image_core_score": describe([float(r.get("image_core_score") or 0.0) for r in selected]),
        "selected_xml_traffic_score": describe([float(r.get("xml_traffic_score") or 0.0) for r in selected]),
        "cluster_quota_top20": dict(list(cluster_summary.items())[:20]),
    }


def write_summary_md(summary: Mapping[str, Any], path: str) -> None:
    score = summary["selected_image_core_score"]
    lines = [
        "# zhData-Core-XML Image Selection Summary",
        "",
        f"- Input: {summary['input']}",
        f"- Output: {summary['output']}",
        f"- Candidate images: {summary['candidate_images']}",
        f"- Selected images: {summary['selected_images']}",
        f"- Eval overlap count: {summary['eval_overlap_count']}",
        f"- Selected clusters: {summary['selected_cluster_count']}",
        f"- Selected XML has rate: {summary['xml_has_rate_selected']}",
        "",
        "## Selected ImageCoreScore",
        "",
        "| Min | Mean | P50 | P90 | P95 | Max |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {score['min']:.6f} | {score['mean']:.6f} | {score['p50']:.6f} | {score['p90']:.6f} | {score['p95']:.6f} | {score['max']:.6f} |",
    ]
    write_text(lines, path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_input = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "images", "image_xml_evidence.jsonl")
    default_eval = os.path.join(LOCAL_OUTPUTS_ROOT, "eval", "eval-balanced-1750.jsonl")
    default_output = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "images", "selected_images_core15_xml.jsonl")
    default_summary_json = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "selected_images_core15_xml_summary.json")
    default_summary_md = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "selected_images_core15_xml_summary.md")
    parser = argparse.ArgumentParser(description="Select zhData-Core-XML images with cluster quota.")
    parser.add_argument("--input", default=default_input)
    parser.add_argument("--eval-file", default=default_eval)
    parser.add_argument("--dataset-root", default=LOCAL_DATASET_ROOT)
    parser.add_argument("--output", default=default_output)
    parser.add_argument("--summary-json", default=default_summary_json)
    parser.add_argument("--summary-md", default=default_summary_md)
    parser.add_argument("--ratio", type=float, default=0.15)
    parser.add_argument("--budget", type=int, default=0)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--redundancy-lambda", type=float, default=0.05)
    parser.add_argument("--min-per-nonempty-cluster", action="store_true")
    parser.add_argument("--allow-eval-overlap", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = select_core_images(args)
    print(json.dumps({
        "candidate_images": summary["candidate_images"],
        "selected_images": summary["selected_images"],
        "eval_overlap_count": summary["eval_overlap_count"],
        "output": summary["output"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
