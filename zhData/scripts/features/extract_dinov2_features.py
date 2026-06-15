#!/usr/bin/env python
"""CLI wrapper for zhdata.features.dinov2_features."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhdata.features.dinov2_features import main


if __name__ == "__main__":
    main()

