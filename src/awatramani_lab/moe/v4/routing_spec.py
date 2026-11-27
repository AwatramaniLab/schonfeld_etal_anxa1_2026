"""Excluded leaves and family labels for the HMoE hierarchy."""

from __future__ import annotations

EXCLUDED_LEAVES = [
    "Lef1",
    "Gad2:Syndig1",
]


def infer_family_from_subtype(subtype: str) -> str:
    """Infer family from a mouse subtype label (e.g. ``"Sox6:Vcan"`` -> ``"Sox6"``)."""
    s = str(subtype)
    if ":" in s:
        pref = s.split(":", 1)[0]
        if pref in {"Gad2", "Sox6", "Calb1", "Lef1"}:
            return pref
    if "Gad2" in s:
        return "Gad2"
    if "Sox6" in s:
        return "Sox6"
    if "Calb1" in s:
        return "Calb1"
    if "Lef1" in s:
        return "Lef1"
    return "Other"


def infer_family_from_human_celltype(cell_type: str) -> str:
    """Infer family from a human Cell_Type label (e.g. ``"SOX6_AGTR1"`` -> ``"Sox6"``)."""
    s = str(cell_type).upper()
    if s.startswith("SOX6"):
        return "Sox6"
    if s.startswith("CALB1"):
        return "Calb1"
    if s.startswith("GAD2"):
        return "Gad2"
    if s.startswith("LEF1"):
        return "Lef1"
    return "Other"
