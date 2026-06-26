#!/usr/bin/env python
"""CLI wrapper for PreSel-Traffic MITS-style ShareGPT export."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhdata.selection.presel_traffic import make_mitsstyle_flat_and_sharegpt, parse_mitsstyle_args


if __name__ == "__main__":
    summary = make_mitsstyle_flat_and_sharegpt(parse_mitsstyle_args())
    print({
        "sharegpt_samples": summary["sharegpt_samples"],
        "qa_turns": summary["qa_turns"],
        "sharegpt_output": summary["sharegpt_output"],
    })
