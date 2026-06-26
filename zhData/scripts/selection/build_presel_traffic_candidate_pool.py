#!/usr/bin/env python
"""CLI wrapper for PreSel-Traffic candidate pool construction."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhdata.selection.presel_traffic import build_candidate_pool, parse_candidate_args


if __name__ == "__main__":
    summary = build_candidate_pool(parse_candidate_args())
    print({
        "candidate_images": summary["candidate_images"],
        "candidate_qa": summary["candidate_qa"],
        "output": summary["output"],
    })
