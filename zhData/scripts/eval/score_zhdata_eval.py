#!/usr/bin/env python
"""Score zhData eval predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhdata.eval.metrics import score_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score zhData prediction JSONL files.")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--judge-scores", default=None)
    parser.add_argument("--scoring-profile", default="strict", choices=["strict", "relaxed"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = score_predictions(
        predictions_path=args.predictions,
        output_dir=args.output_dir,
        judge_scores_path=args.judge_scores,
        scoring_profile=args.scoring_profile,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
