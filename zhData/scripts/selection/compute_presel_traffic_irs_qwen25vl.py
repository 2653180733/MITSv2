#!/usr/bin/env python
"""CLI wrapper for Qwen2.5-VL PreSel IRS computation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhdata.selection.irs_qwen25vl import main


if __name__ == "__main__":
    main()
