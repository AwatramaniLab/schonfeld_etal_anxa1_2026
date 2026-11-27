#!/usr/bin/env python3
"""Freeze the heatmap matrices and significance tables for Figure 4a and Supplementary Figure 4a.

Run: M2H_SOURCE_ROOT=/path/to/source-workspace python freeze_mouse_panels.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.display import GROUPS, SIG, dump
from mouse.panels import REGIONS, display_matrix, load, superbins


def main():
    for stem, tag in (("panelB_mouse", "LRRK2"), ("panelD_salmani", "Salmani")):
        bl, bins, w = load(tag)
        agg = superbins(bl, bins, w)
        dump(stem, display_matrix(bl, bins, w), SIG.compute(agg[["region"] + GROUPS], REGIONS))


if __name__ == "__main__":
    main()
