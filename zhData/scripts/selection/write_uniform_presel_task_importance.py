#!/usr/bin/env python
"""Write a uniform task-importance JSON before real IRS is available."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhdata.selection.presel_traffic import parse_uniform_importance_args, write_uniform_task_importance


if __name__ == "__main__":
    summary = write_uniform_task_importance(parse_uniform_importance_args())
    print(summary)
