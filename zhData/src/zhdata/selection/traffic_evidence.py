"""Compute traffic evidence and difficulty scores for candidate images."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from statistics import mean
from typing import Any

from zhdata.utils.io import ensure_parent, read_jsonl, write_json, write_text
from zhdata.utils.paths import LOCAL_OUTPUTS_ROOT

CORE_TASKS = {"background", "recognition", "counting", "localization", "reasoning"}
HARD_SCENES = {"accident", "construction", "firesmoke", "jam"}
ADVERSE_TOKENS = {"rain", "snow", "fog", "dust", "night", "dark", "low_light", "low-light"}

EVIDENCE_WEIGHTS = {
    "task_coverage": 0.30,
    "positive_label_score": 0.25,
    "counting_evidence": 0.20,
    "localization_evidence": 0.20,
    "query_object_coverage": 0.05,
}
DIFFICULTY_WEIGHTS = {
    "hard_scene": 0.30,
    "high_count_evidence": 0.25,
    "localization_positive": 0.25,
    "multi_task_evidence": 0.10,
    "adverse_condition": 0.10,
}


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def list_len(value: Any) -> int:
    return len(value) if isinstance(value, list) else 0


def safe_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def percentile(values: Sequence[int], q: float) -> float:
    if not values:
        return 1.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(max(ordered[0], 1))
    pos = (len(ordered) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(max(ordered[low], 1))
    weight = pos - low
    result = ordered[low] * (1.0 - weight) + ordered[high] * weight
    return float(max(result, 1.0))


def log_norm(value: int | float, p95: int | float) -> float:
    denom = math.log1p(max(float(p95), 1.0))
    if denom <= 0:
        return 0.0
    return clamp01(math.log1p(max(float(value), 0.0)) / denom)


def task_coverage(record: Mapping[str, Any]) -> float:
    tasks = set(str(task) for task in (record.get("task_tags") or []))
    return clamp01(len(tasks & CORE_TASKS) / len(CORE_TASKS))


def has_adverse_condition(record: Mapping[str, Any]) -> float:
    parts: list[str] = []
    for key in ["weather_type", "time_type", "scene"]:
        value = record.get(key)
        if value is not None:
            parts.append(str(value).lower())
    for label in record.get("positive_labels") or []:
        parts.append(str(label).lower())
    text = " ".join(parts).replace("-", "_").replace(" ", "_")
    return 1.0 if any(token in text for token in ADVERSE_TOKENS) else 0.0


def compute_norm_stats(candidate_path: str, limit: int = 0) -> dict[str, float]:
    qa_counts: list[int] = []
    positive_label_counts: list[int] = []
    object_counts: list[int] = []
    counting_positive_counts: list[int] = []
    localization_positive_counts: list[int] = []
    total = 0
    for record in read_jsonl(candidate_path):
        if limit and total >= limit:
            break
        total += 1
        qa_counts.append(safe_int(record.get("qa_count")))
        positive_label_counts.append(list_len(record.get("positive_labels")))
        object_counts.append(list_len(record.get("object_classes")))
        counting_positive_counts.append(safe_int(record.get("counting_positive_qa")))
        localization_positive_counts.append(safe_int(record.get("localization_positive_qa")))
    return {
        "records_seen": total,
        "qa_count_p95": percentile(qa_counts, 0.95),
        "positive_label_count_p95": percentile(positive_label_counts, 0.95),
        "object_class_count_p95": percentile(object_counts, 0.95),
        "counting_positive_qa_p95": percentile(counting_positive_counts, 0.95),
        "localization_positive_qa_p95": percentile(localization_positive_counts, 0.95),
    }


def compute_components(record: Mapping[str, Any], stats: Mapping[str, float]) -> dict[str, float]:
    counting_positive = safe_int(record.get("counting_positive_qa"))
    localization_positive_count = safe_int(record.get("localization_positive_qa"))
    components = {
        "task_coverage": task_coverage(record),
        "positive_label_score": log_norm(list_len(record.get("positive_labels")), stats["positive_label_count_p95"]),
        "counting_evidence": log_norm(counting_positive, stats["counting_positive_qa_p95"]),
        "localization_evidence": log_norm(localization_positive_count, stats["localization_positive_qa_p95"]),
        "query_object_coverage": log_norm(list_len(record.get("object_classes")), stats["object_class_count_p95"]),
        "qa_richness": log_norm(safe_int(record.get("qa_count")), stats["qa_count_p95"]),
        "hard_scene": 1.0 if str(record.get("scene") or "") in HARD_SCENES else 0.0,
        "high_count_evidence": log_norm(counting_positive, stats["counting_positive_qa_p95"]),
        "localization_positive": 1.0 if localization_positive_count > 0 else 0.0,
        "multi_task_evidence": task_coverage(record),
        "adverse_condition": has_adverse_condition(record),
    }
    return {key: clamp01(value) for key, value in components.items()}


def weighted_score(components: Mapping[str, float], weights: Mapping[str, float]) -> float:
    return clamp01(sum(float(weights[key]) * float(components.get(key, 0.0)) for key in weights))


def score_record(record: Mapping[str, Any], stats: Mapping[str, float]) -> dict[str, Any]:
    components = compute_components(record, stats)
    item = dict(record)
    item["traffic_evidence"] = components
    item["evidence_score"] = round(weighted_score(components, EVIDENCE_WEIGHTS), 6)
    item["difficulty_score"] = round(weighted_score(components, DIFFICULTY_WEIGHTS), 6)
    return item


def summarize(scored_records: Iterable[Mapping[str, Any]], stats: Mapping[str, float], input_path: str, output_path: str, limit: int) -> dict[str, Any]:
    evidence_scores: list[float] = []
    difficulty_scores: list[float] = []
    scene_counts: Counter[str] = Counter()
    scene_evidence: dict[str, list[float]] = defaultdict(list)
    scene_difficulty: dict[str, list[float]] = defaultdict(list)
    hard_scene_images = 0
    adverse_images = 0
    localization_positive_images = 0
    high_count_positive_images = 0
    total = 0

    for record in scored_records:
        total += 1
        evidence = float(record.get("evidence_score") or 0.0)
        difficulty = float(record.get("difficulty_score") or 0.0)
        evidence_scores.append(evidence)
        difficulty_scores.append(difficulty)
        scene = str(record.get("scene") or "unknown")
        scene_counts[scene] += 1
        scene_evidence[scene].append(evidence)
        scene_difficulty[scene].append(difficulty)
        comp = record.get("traffic_evidence") or {}
        if float(comp.get("hard_scene") or 0.0) > 0:
            hard_scene_images += 1
        if float(comp.get("adverse_condition") or 0.0) > 0:
            adverse_images += 1
        if float(comp.get("localization_positive") or 0.0) > 0:
            localization_positive_images += 1
        if float(comp.get("high_count_evidence") or 0.0) > 0:
            high_count_positive_images += 1

    def describe(values: Sequence[float]) -> dict[str, float]:
        if not values:
            return {"min": 0.0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0}
        scaled = [int(round(v * 1_000_000)) for v in values]
        return {
            "min": min(values),
            "mean": mean(values),
            "p50": percentile(scaled, 0.50) / 1_000_000,
            "p90": percentile(scaled, 0.90) / 1_000_000,
            "p95": percentile(scaled, 0.95) / 1_000_000,
            "max": max(values),
        }

    return {
        "input": input_path,
        "output": output_path,
        "limit": limit,
        "candidate_images": total,
        "selection_budget_15pct": int(math.floor(total * 0.15)),
        "normalization": dict(stats),
        "evidence_score": describe(evidence_scores),
        "difficulty_score": describe(difficulty_scores),
        "hard_scene_images": hard_scene_images,
        "adverse_condition_images": adverse_images,
        "localization_positive_images": localization_positive_images,
        "high_count_positive_images": high_count_positive_images,
        "scene_counts": dict(sorted(scene_counts.items())),
        "scene_mean_evidence_score": {scene: mean(values) for scene, values in sorted(scene_evidence.items())},
        "scene_mean_difficulty_score": {scene: mean(values) for scene, values in sorted(scene_difficulty.items())},
        "evidence_weights": dict(EVIDENCE_WEIGHTS),
        "difficulty_weights": dict(DIFFICULTY_WEIGHTS),
    }


def write_summary_md(summary: Mapping[str, Any], path: str) -> None:
    lines = [
        "# Traffic Evidence Score Summary",
        "",
        f"- Input: {summary['input']}",
        f"- Output: {summary['output']}",
        f"- Candidate images: {summary['candidate_images']}",
        f"- 15% image budget: {summary['selection_budget_15pct']}",
        f"- Hard-scene images: {summary['hard_scene_images']}",
        f"- Adverse-condition images: {summary['adverse_condition_images']}",
        f"- Localization-positive images: {summary['localization_positive_images']}",
        f"- High-count-positive images: {summary['high_count_positive_images']}",
        "",
        "## Score Statistics",
        "",
        "| Score | Min | Mean | P50 | P90 | P95 | Max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ["evidence_score", "difficulty_score"]:
        stats = summary[key]
        lines.append(
            f"| {key} | {stats['min']:.6f} | {stats['mean']:.6f} | {stats['p50']:.6f} | {stats['p90']:.6f} | {stats['p95']:.6f} | {stats['max']:.6f} |"
        )
    for title, key in [
        ("Scene Counts", "scene_counts"),
        ("Scene Mean Evidence Score", "scene_mean_evidence_score"),
        ("Scene Mean Difficulty Score", "scene_mean_difficulty_score"),
    ]:
        lines.extend(["", f"## {title}", "", "| Key | Value |", "|---|---:|"])
        for name, value in summary.get(key, {}).items():
            if isinstance(value, float):
                lines.append(f"| {name} | {value:.6f} |")
            else:
                lines.append(f"| {name} | {value} |")
    write_text(lines, path)


def compute_scores(args: argparse.Namespace) -> dict[str, Any]:
    norm_stats = compute_norm_stats(args.input, args.limit)
    ensure_parent(args.output)
    scored_for_summary: list[dict[str, Any]] = []
    written = 0
    with open(args.output, "w", encoding="utf-8") as handle:
        for record in read_jsonl(args.input):
            if args.limit and written >= args.limit:
                break
            scored = score_record(record, norm_stats)
            handle.write(json.dumps(scored, ensure_ascii=False) + "\n")
            scored_for_summary.append(scored)
            written += 1
    summary = summarize(scored_for_summary, norm_stats, args.input, args.output, args.limit)
    write_json(summary, args.summary_json)
    write_summary_md(summary, args.summary_md)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_input = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "images", "candidate_pool.jsonl")
    default_output = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "images", "image_traffic_evidence.jsonl")
    default_summary_json = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "image_traffic_evidence_summary.json")
    default_summary_md = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "image_traffic_evidence_summary.md")
    parser = argparse.ArgumentParser(description="Compute EvidenceScore and DifficultyScore for zhData candidate images.")
    parser.add_argument("--input", default=default_input)
    parser.add_argument("--output", default=default_output)
    parser.add_argument("--summary-json", default=default_summary_json)
    parser.add_argument("--summary-md", default=default_summary_md)
    parser.add_argument("--limit", type=int, default=0, help="Optional record limit for smoke tests. 0 means full file.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = compute_scores(args)
    print(json.dumps({
        "candidate_images": summary["candidate_images"],
        "selection_budget_15pct": summary["selection_budget_15pct"],
        "output": args.output,
        "summary_json": args.summary_json,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
