#!/usr/bin/env python
"""CLI wrapper for zhdata.selection.auto3_calibrated_refine."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhdata.selection.auto3_calibrated_refine import main


if __name__ == "__main__":
    main()
