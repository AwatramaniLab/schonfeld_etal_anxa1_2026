#!/usr/bin/env python3
"""Supplementary Figure 5 panel: DaTscan % depletion by genotype, MNI montage.

Run: python figures/fig5_datscan_depletion/code/panel_genetics_spatial.py
"""
from fig5_common import FROZEN, PANELS
from slice_render import render_montage

render_montage(FROZEN / "slices_genetics_spatial.npz", PANELS / "genetics_spatial")
