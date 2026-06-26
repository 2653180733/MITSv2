#!/usr/bin/env python
"""Sample a balanced subset for faster PreSel IRS computation."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhdata.utils.io import ensure_parent, read_jsonl, write_json, write_text

TASKS = ("background", "recognition", "counting", "localization", "reasoning")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample balanced per-task QA records for IRS.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--summary-md", required=True)
    parser.add_argument("--per-task", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260623)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    buckets: dict[str, list[dict]] = defaultdict(list)
    source_counts: Counter[str] = Counter()
    for record in read_jsonl(args.input):
        task = str(record.get("task") or "unknown")
        source_counts[task] += 1
        if task in TASKS:
            buckets[task].append(record)

    selected: list[dict] = []
    selected_counts: Counter[str] = Counter()
    for task in TASKS:
        records = list(buckets.get(task, []))
        rng.shuffle(records)
        take = min(args.per_task, len(records))
        selected.extend(records[:take])
        selected_counts[task] = take
    selected.sort(key=lambda item: (TASKS.index(str(item.get("task"))) if str(item.get("task")) in TASKS else 99, str(item.get("id") or "")))

    ensure_parent(args.output)
    with open(args.output, "w", encoding="utf-8") as handle:
        for record in selected:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "input": args.input,
        "output": args.output,
        "per_task": args.per_task,
        "seed": args.seed,
        "source_counts": dict(sorted(source_counts.items())),
        "selected_counts": dict(sorted(selected_counts.items())),
        "selected_total": len(selected),
    }
    write_json(summary, args.summary_json)
    lines = [
        "# PreSel IRS Balanced Subset Summary",
        "",
        f"- Input: {args.input}",
        f"- Output: {args.output}",
        f"- Per task target: {args.per_task}",
        f"- Selected total: {len(selected)}",
        f"- Seed: {args.seed}",
        "",
        "| Task | Source | Selected |",
        "|---|---:|---:|",
    ]
    for task in TASKS:
        lines.append(f"| {task} | {source_counts.get(task, 0)} | {selected_counts.get(task, 0)} |")
    write_text(lines, args.summary_md)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
