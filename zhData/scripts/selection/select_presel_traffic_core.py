#!/usr/bin/env python
"""CLI wrapper for PreSel-Traffic core image selection."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhdata.selection.presel_traffic import parse_core_args, select_core_images


if __name__ == "__main__":
    summary = select_core_images(parse_core_args())
    print({
        "candidate_images": summary["candidate_images"],
        "selected_images": summary["selected_images"],
        "output": summary["output"],
    })
