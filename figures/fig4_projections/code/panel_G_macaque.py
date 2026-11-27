#!/usr/bin/env python3
"""Supplementary Figure 4b: macaque (Allen HMBA) communication-affinity heatmap.

Run: python figures/fig4_projections/code/panel_G_macaque.py
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE))
import figio
from heatmap import plot_grouped_broad_heatmap, GROUP_COLORS, panel_fig
from fig4_common import load_panel, SIG_NOTE, OUT


def main():
    mat, sig = load_panel("panelG_macaque")
    row_color = {g: GROUP_COLORS[g] for g in mat.index}
    fig, ax = panel_fig(len(mat.columns), top_in=0.80, bottom_in=0.58)
    plot_grouped_broad_heatmap(
        ax, mat, row_color, title="Macaque (Allen HMBA)",
        colorbar_label="enrichment / depletion (norm. -1..1)",
        show_territories=True, sig=sig, sig_note=SIG_NOTE)
    figio.save_panel(fig, OUT / "panelG_macaque_projection")


if __name__ == "__main__":
    main()
