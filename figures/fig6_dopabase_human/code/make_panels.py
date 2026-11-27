#!/usr/bin/env python3
"""Crop the Figure 6 panels out of the frozen full-window captures.

Run: python figures/fig6_dopabase_human/code/make_panels.py
"""
from fig6_common import crop

A_HERO = (0, 0, 1680, 810)

A_INSET = (520, 165, 840, 470)

CROPS = [
    ("A_hero", "D1_drug_umap", A_HERO, 183),
    ("A_inset", "A_umap_hmoe", A_INSET, 34),

    ("B_step2_forest", "B3_fda_step3", (365, 336, 1275, 286), 183),
    ("C_step3_landscape", "B3_fda_step3", (365, 920, 1275, 520), 99),

    ("D_dossier", "F_dossier_tall", (688, 900, 970, 600), 81),
    ("D_dossier_lower", "F_dossier_tall", (688, 1660, 970, 520), 81),

    ("E_scdrs_heatmap", "C_scdrs_heatmap", (365, 862, 1285, 390), 99),
]


def main():
    for name, state, box, mm in CROPS:
        crop(state, box, name, panel_mm=mm)


if __name__ == "__main__":
    main()
