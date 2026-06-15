#!/usr/bin/env python
"""Check whether candidate records overlap with a held-out eval set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhdata.eval.exclusion import build_eval_excluder, excluder_summary, is_eval_excluded
from zhdata.utils.io import read_json_or_jsonl
from zhdata.utils.paths import LOCAL_DATASET_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check eval leakage in candidate image/QA records.")
    parser.add_argument("--eval", action="append", dest="eval_paths", required=True, help="Eval JSON/JSONL file. Repeatable.")
    parser.add_argument("--candidates", required=True, help="Candidate JSON/JSONL records to check.")
    parser.add_argument("--dataset-root", default=LOCAL_DATASET_ROOT)
    parser.add_argument("--max-examples", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    excluder = build_eval_excluder(args.eval_paths, args.dataset_root)
    total = 0
    overlap_count = 0
    examples = []
    for record in read_json_or_jsonl(args.candidates):
        total += 1
        if is_eval_excluded(record, excluder, args.dataset_root):
            overlap_count += 1
            if len(examples) < args.max_examples:
                examples.append(record)
    result = {
        "candidate_path": args.candidates,
        "records_checked": total,
        "overlap_count": overlap_count,
        "overlap_examples": examples,
        "eval_excluder": excluder_summary(excluder),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if overlap_count:
        raise SystemExit(2)


if __name__ == "__main__":
    main()