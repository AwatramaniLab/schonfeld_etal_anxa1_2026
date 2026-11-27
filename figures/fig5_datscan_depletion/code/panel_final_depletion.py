#!/usr/bin/env python3
"""Figure 5 panel: DaTscan PD-versus-HC % dopamine depletion, axial and coronal MNI montage.

Run: python figures/fig5_datscan_depletion/code/panel_final_depletion.py
"""
from fig5_common import FROZEN, PANELS
from slice_render import render_montage

render_montage(FROZEN / "slices_final_depletion.npz", PANELS / "final_depletion")
