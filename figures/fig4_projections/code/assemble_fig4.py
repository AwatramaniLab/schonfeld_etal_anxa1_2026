#!/usr/bin/env python3
"""Preview montages of the Figure 4 and Supplementary Figure 4 panels.

Run: python figures/fig4_projections/code/assemble_fig4.py
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
import figio

PANELS = HERE.parent / "output" / "panels"
OUT = HERE.parent / "output"


def load(stem, max_w=1600):
    im = Image.open(PANELS / f"{stem}.png").convert("RGB")
    if im.size[0] > max_w:
        im = im.resize((max_w, int(max_w * im.size[1] / im.size[0])))
    return np.asarray(im)


def show(ax, stem, caption):
    ax.imshow(load(stem)); ax.set_title(caption, fontsize=9); ax.axis("off")


def main():
    fig = plt.figure(figsize=(20, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.12, wspace=0.06,
                  height_ratios=[1.0, 1.15])
    show(fig.add_subplot(gs[0, 0]), "panelB_mouse_projection", "a  Mouse (Gaertner and Oram et al.)")
    show(fig.add_subplot(gs[0, 1]), "mouse_enrichment_series", "b  Mouse coronal fields")
    show(fig.add_subplot(gs[0, 2]), "panelA_human_projection", "d  Human (Allen HMBA-BG)")
    show(fig.add_subplot(gs[1, 0]), "mouse_tracing_validation", "c  Mouse tracing validation")
    show(fig.add_subplot(gs[1, 1:]), "fig4e_spatial_fields",
         "e  Human spatial fields (MERSCOPE and Slide-tags)")
    figio.save_panel(fig, OUT / "fig4_main", pad_inches=0.1)

    fig = plt.figure(figsize=(20, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.16, wspace=0.06, height_ratios=[1.0, 1.05])
    show(fig.add_subplot(gs[0, 0]), "panelD_salmani_projection", "a  Mouse (Yaghmaeian Salmani et al.)")
    show(fig.add_subplot(gs[0, 1]), "panelF_kraft_projection", "c  Human (Kraft et al.)")
    show(fig.add_subplot(gs[0, 2]), "panelG_macaque_projection", "b  Macaque (Allen HMBA)")
    show(fig.add_subplot(gs[1, :]), "supp4d_spatial_fields",
         "d  Human spatial fields (MERSCOPE only)")
    figio.save_panel(fig, OUT / "fig4_supp", pad_inches=0.1)


if __name__ == "__main__":
    main()
