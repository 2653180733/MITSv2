#!/usr/bin/env python
"""CLI wrapper for PreSel-Traffic reference set construction."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhdata.selection.presel_traffic import build_reference_set, parse_reference_args


if __name__ == "__main__":
    summary = build_reference_set(parse_reference_args())
    print({
        "candidate_images": summary["candidate_images"],
        "selected_images": summary["selected_images"],
        "output": summary["output"],
    })
