#!/usr/bin/env python3
"""Supplementary Figure 5 panel: DaTscan % depletion by time since motor onset, MNI montage.

Run: python figures/fig5_datscan_depletion/code/panel_staging_time.py
"""
from fig5_common import FROZEN, PANELS
from slice_render import render_montage

render_montage(FROZEN / "slices_staging_time.npz", PANELS / "staging_time")
