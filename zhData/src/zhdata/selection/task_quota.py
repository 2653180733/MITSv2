"""Data-driven task quota estimation for zhData-Core-XML."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

from zhdata.utils.io import read_json_or_jsonl, read_jsonl, write_json, write_text
from zhdata.utils.paths import LOCAL_OUTPUTS_ROOT


TASKS = ["recognition", "counting", "localization", "reasoning", "background"]
BALANCE_PRIOR = {
    "recognition": 0.20,
    "counting": 0.20,
    "localization": 0.25,
    "reasoning": 0.20,
    "background": 0.15,
}


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def normalize(scores: Mapping[str, float]) -> dict[str, float]:
    total = sum(max(0.0, value) for value in scores.values())
    if total <= 0:
        return {task: 1.0 / len(scores) for task in scores}
    return {task: max(0.0, value) / total for task, value in scores.items()}


def bounded_normalize(scores: Mapping[str, float], min_quota: float, max_quota: float) -> dict[str, float]:
    quotas = normalize(scores)
    for _ in range(20):
        bounded = {task: clamp(value, min_quota, max_quota) for task, value in quotas.items()}
        fixed = {task: value for task, value in bounded.items() if value in {min_quota, max_quota}}
        free = [task for task in quotas if task not in fixed]
        remaining = 1.0 - sum(fixed.values())
        if not free:
            total = sum(bounded.values())
            return {task: value / total for task, value in bounded.items()}
        free_scores = {task: scores.get(task, 0.0) for task in free}
        free_norm = normalize(free_scores)
        next_quotas = dict(fixed)
        next_quotas.update({task: free_norm[task] * remaining for task in free})
        if max(abs(next_quotas[task] - quotas[task]) for task in quotas) < 1e-6:
            quotas = next_quotas
            break
        quotas = next_quotas
    total = sum(quotas.values())
    return {task: value / total for task, value in quotas.items()}


def load_model_difficulty(path: str | None) -> dict[str, float]:
    if not path or not os.path.exists(path):
        return {task: 0.0 for task in TASKS}
    losses: dict[str, list[float]] = defaultdict(list)
    for record in read_json_or_jsonl(path):
        task = str(record.get("task") or "")
        if task not in TASKS:
            continue
        value = record.get("answer_loss", record.get("loss", record.get("nll")))
        try:
            losses[task].append(float(value))
        except (TypeError, ValueError):
            continue
    means = {task: mean(values) if values else 0.0 for task, values in losses.items()}
    normalized = normalize(means)
    return {task: normalized.get(task, 0.0) for task in TASKS}


def evidence_availability(pool_input: str) -> dict[str, float]:
    counts: Counter[str] = Counter()
    quality: Counter[str] = Counter()
    for record in read_jsonl(pool_input):
        task = str(record.get("task") or "")
        if task not in TASKS:
            continue
        counts[task] += 1
        if task == "localization":
            quality[task] += 1 if int(record.get("bbox_count") or 0) > 0 or int(record.get("small_bbox_count") or 0) > 0 else 0
        elif task == "counting":
            quality[task] += 1 if str(record.get("count_bin") or "") in {"0", "1", "2-3", "4+"} else 0
        elif task == "recognition":
            quality[task] += 1 if record.get("answer") else 0
        else:
            quality[task] += 1 if record.get("question") and record.get("answer") else 0
    raw = {
        task: math.log1p(counts[task]) * (0.5 + 0.5 * (quality[task] / counts[task] if counts[task] else 0.0))
        for task in TASKS
    }
    return normalize(raw)


def estimate_task_quota(args: argparse.Namespace) -> dict[str, Any]:
    model_difficulty = load_model_difficulty(args.model_loss)
    availability = evidence_availability(args.pool_input)
    prior = normalize(BALANCE_PRIOR)
    raw = {
        task: (
            args.model_weight * model_difficulty.get(task, 0.0)
            + args.evidence_weight * availability.get(task, 0.0)
            + args.prior_weight * prior.get(task, 0.0)
        )
        for task in TASKS
    }
    quotas = bounded_normalize(raw, args.min_task_quota, args.max_task_quota)
    summary = {
        "pool_input": args.pool_input,
        "model_loss": args.model_loss,
        "output": args.output,
        "weights": {
            "model_difficulty": args.model_weight,
            "evidence_availability": args.evidence_weight,
            "balance_prior": args.prior_weight,
        },
        "bounds": {"min_task_quota": args.min_task_quota, "max_task_quota": args.max_task_quota},
        "model_difficulty": model_difficulty,
        "evidence_availability": availability,
        "balance_prior": prior,
        "raw_scores": raw,
        "task_quota": quotas,
        "quota_source": "model_loss+evidence+prior" if args.model_loss and os.path.exists(args.model_loss) else "evidence+prior_no_model_loss",
    }
    write_json(summary, args.output)
    write_summary_md(summary, args.summary_md)
    return summary


def write_summary_md(summary: Mapping[str, Any], path: str) -> None:
    lines = [
        "# zhData-Core-XML Task Quota Summary",
        "",
        f"- Pool input: {summary['pool_input']}",
        f"- Model loss: {summary.get('model_loss') or 'none'}",
        f"- Quota source: {summary['quota_source']}",
        "",
        "| Task | Quota | ModelDifficulty | EvidenceAvailability | Prior |",
        "|---|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        lines.append(
            f"| {task} | {summary['task_quota'].get(task, 0.0):.4f} | "
            f"{summary['model_difficulty'].get(task, 0.0):.4f} | "
            f"{summary['evidence_availability'].get(task, 0.0):.4f} | "
            f"{summary['balance_prior'].get(task, 0.0):.4f} |"
        )
    write_text(lines, path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_pool = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "qa", "selected_image_core15_xml_qa_pool.jsonl")
    default_output = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "task_quota_core15_xml_3b.json")
    default_summary_md = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "task_quota_core15_xml_3b_summary.md")
    parser = argparse.ArgumentParser(description="Estimate zhData-Core-XML task quotas.")
    parser.add_argument("--pool-input", default=default_pool)
    parser.add_argument("--model-loss", default=None, help="Optional JSON/JSONL with task and answer_loss/loss fields.")
    parser.add_argument("--output", default=default_output)
    parser.add_argument("--summary-md", default=default_summary_md)
    parser.add_argument("--model-weight", type=float, default=0.50)
    parser.add_argument("--evidence-weight", type=float, default=0.30)
    parser.add_argument("--prior-weight", type=float, default=0.20)
    parser.add_argument("--min-task-quota", type=float, default=0.10)
    parser.add_argument("--max-task-quota", type=float, default=0.35)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = estimate_task_quota(args)
    print(json.dumps({
        "quota_source": summary["quota_source"],
        "task_quota": summary["task_quota"],
        "output": summary["output"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
