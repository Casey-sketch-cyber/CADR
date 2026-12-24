#!/usr/bin/env python3
"""Build Fig. 2 with the same checks and outputs as Fig. 1.

    FIGGENIE=<path to skills/figgenie-paper-diagram> python build_fig2.py <empty work directory>
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fig1"))
from build_fig1 import build  # noqa: E402

if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(), HERE, "fig2_timing", "make_fig2.py")
