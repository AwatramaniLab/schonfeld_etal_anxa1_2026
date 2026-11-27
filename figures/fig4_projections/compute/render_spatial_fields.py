#!/usr/bin/env python3
"""Render the human communication-affinity fields on the Allen human reference for Figure 4e or Supplementary Figure 4d.

Run: python figures/fig4_projections/compute/render_spatial_fields.py fig4e
"""
import os
import sys
from collections import OrderedDict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

FIG4 = Path(__file__).resolve().parents[1]
DATA = FIG4 / "frozen" / "extended_arm"
OUT = FIG4 / "output" / "panels"
PANELS = {
    "fig4e": ("arm2_matched_panelA_locked_bins.parquet", "fig4e_spatial_fields"),
    "supp4d": ("arm1_matched_panelA_locked_bins.parquet", "supp4d_spatial_fields"),
}

ATLAS_NAME = "allen_human_500um"
DPI = 600
LEVELS_MM = (-8.0, -4.0, 0.0, 4.0, 8.0)
SLAB_HALF_MM = 4.5
CROP_PAD_VOX = 160
SIGMA_PUTAMEN, SIGMA_OTHER = 2.3, 3.6
NORM_PCTILE = 75.0
MAG_PCTILE = 85.0
MAG_FLOOR = 0.50

ATLAS_IDS = {
    "CaH": (10335,),
    "CaB": (10336,),
    "CaT": (10337,),
    "Pu": (10338,),
    "NAC": (10339,),
    "GP": (10342, 10343, 10344),
    "LV": (10596, 10597, 10598, 10599, 10600, 266441657),
}
STR_IDS = ATLAS_IDS["CaH"] + ATLAS_IDS["CaB"] + ATLAS_IDS["CaT"] + ATLAS_IDS["Pu"] + ATLAS_IDS["NAC"]
SIGNAL_IDS = STR_IDS + ATLAS_IDS["GP"]
STRUCTURES = OrderedDict([
    ("Caudate", ("CaH", "CaB", "CaT")),
    ("Pu", ("PuR", "PuC", "PuPV")),
    ("NAC", ("NACc", "NACs")),
])
STRUCTURE_LABELS = {"Caudate": "Caudate", "Pu": "Putamen", "NAC": "NAc"}
CENTERING_GROUPS = (("PuR", "PuC", "PuPV"), ("CaH", "CaB", "CaT"), ("NACc", "NACs"))

KAMATH_COUNTS = {
    "Sox6:Tafa1": 5068, "Sox6:Arhgap28": 3386, "Sox6:Vcan": 2438, "Sox6:Tmem132d": 2233,
    "Sox6:Kcnmb2": 674, "Sox6:March3": 336,
    "Calb1:Ptprt": 1893, "Calb1:Sulf1": 1418, "Calb1:Sox6": 1123, "Calb1:Pde11a": 1101,
    "Calb1:Kctd8": 699, "Calb1:Gipr": 684, "Calb1:Ccdc192": 424, "Calb1:Lpar1": 359,
    "Calb1:Stac": 144, "Calb1:Chrm2": 68,
}
SOX6 = ["Sox6:Tafa1", "Sox6:Vcan", "Sox6:Kcnmb2", "Sox6:Arhgap28", "Sox6:March3", "Sox6:Tmem132d"]
CALB1 = ["Calb1:Chrm2", "Calb1:Kctd8", "Calb1:Sox6", "Calb1:Sulf1", "Calb1:Ccdc192",
         "Calb1:Lpar1", "Calb1:Pde11a", "Calb1:Gipr", "Calb1:Ptprt", "Calb1:Stac"]
GROUPS = OrderedDict([
    ("Anxa1+\n(Tafa1/Vcan)", ["Sox6:Tafa1", "Sox6:Vcan"]),
    ("Sox6+\n(all 6 subtypes)", SOX6),
    ("Calb1+\n(all subtypes)", CALB1),
])

CMAP = plt.get_cmap("coolwarm")
BG_COLOR = "#FFFFFF"
TEXT_COLOR = "#222222"
PANEL_W_IN = 4.5
ROW_LABEL_X = -0.46
STRUCT_LABEL_X = -0.30
BLOCK_LABEL_FS = 34


def register_helvetica():
    src = Path("/System/Library/Fonts/Helvetica.ttc")
    if not src.exists():
        return
    cache = Path(os.path.expanduser("~/.cache/matplotlib_helvetica"))
    cache.mkdir(parents=True, exist_ok=True)
    targets = {0: cache / "Helvetica.ttf", 1: cache / "Helvetica-Bold.ttf"}
    if any(not p.exists() for p in targets.values()):
        try:
            from fontTools.ttLib import TTCollection
        except ImportError:
            return
        ttc = TTCollection(str(src))
        for i, out in targets.items():
            if i < len(ttc.fonts) and not out.exists():
                ttc.fonts[i].save(str(out))
    for out in targets.values():
        if out.exists():
            fm.fontManager.addfont(str(out))


def configure_matplotlib():
    register_helvetica()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def group_score(bins, members):
    cols = [f"score_{m.replace(':', '_')}" for m in members]
    w = np.asarray([float(KAMATH_COUNTS[m]) for m in members], dtype=float)
    return (bins[cols].to_numpy() * w).sum(axis=1) / w.sum()


def add_enrichment(bins):
    raw = {g: group_score(bins, ms) for g, ms in GROUPS.items()}
    base = np.mean(np.vstack([raw[g] for g in GROUPS]), axis=0)
    pos = base[base > 0]
    eps = float(np.median(pos)) * 0.1 if pos.size else 1e-9
    region = bins["region"].astype(str).to_numpy()
    for i, g in enumerate(GROUPS):
        enr = np.log2((raw[g] + eps) / (base + eps))
        centered = enr.copy()
        for members in CENTERING_GROUPS:
            m = np.isin(region, list(members))
            if m.any():
                centered[m] = centered[m] - centered[m].mean()
        bins[f"enr__{i}"] = np.nan_to_num(centered, nan=0.0, posinf=0.0, neginf=0.0)
        bins[f"mag__{i}"] = np.nan_to_num(np.clip(enr, 0.0, None), nan=0.0, posinf=0.0, neginf=0.0)


def striatum_centroid_mm(atlas):
    ann = atlas.annotation
    vox = np.argwhere(np.isin(ann, STR_IDS))
    vox = vox[vox[:, 2] >= ann.shape[2] // 2]
    return (float(vox[:, 0].mean() * (atlas.resolution[0] / 1000.0)),
            float(vox[:, 1].mean() * (atlas.resolution[1] / 1000.0)))


def mri_background(ref, brain, vent):
    ref = ref.astype(float)
    canvas = np.ones((*ref.shape, 3), dtype=float)
    positive = ref[brain & (ref > 0)]
    if len(positive):
        lo, hi = np.percentile(positive, [1, 99])
        norm = np.clip((ref - lo) / max(hi - lo, 1e-9), 0, 1)
    else:
        norm = np.zeros_like(ref, dtype=float)
    gray = 0.10 + 0.85 * norm[brain]
    canvas[brain] = np.stack([gray, gray, gray], axis=-1)
    if vent is not None and vent.any():
        canvas[vent] = np.array([0.04, 0.04, 0.04])
    return canvas


def crop_bounds(brain, anchor, pad):
    if not anchor.any():
        coords = np.argwhere(brain)
        if len(coords) == 0:
            return 0, brain.shape[0], 0, brain.shape[1]
        r0, c0 = coords.min(axis=0)
        r1, c1 = coords.max(axis=0)
        return (max(0, int(r0) - pad), min(brain.shape[0], int(r1) + pad + 1),
                max(0, int(c0) - pad), min(brain.shape[1], int(c1) + pad + 1))
    coords = np.argwhere(anchor)
    r0, c0 = coords.min(axis=0)
    r1, c1 = coords.max(axis=0)
    mid = brain.shape[1] // 2
    c_left = min(int(c0), 2 * mid - int(c1))
    c_right = max(int(c1), 2 * mid - int(c0))
    return (max(0, int(r0) - pad), min(brain.shape[0], int(r1) + pad + 1),
            max(0, c_left - pad), min(brain.shape[1], c_right + pad + 1))


def extract_slice(atlas, axis, level_mm):
    ann, ref = atlas.annotation, atlas.reference
    dim = 0 if axis == "coronal" else 1
    res = atlas.resolution[dim] / 1000.0
    vox = max(0, min(ann.shape[dim] - 1, int(round(level_mm / res))))
    plane = ann[vox, :, :] if axis == "coronal" else ann[:, vox, :]
    ref_plane = ref[vox, :, :] if axis == "coronal" else ref[:, vox, :]
    full = {name: np.isin(plane, ids) for name, ids in ATLAS_IDS.items()}
    signal = np.isin(plane, SIGNAL_IDS)
    brain = plane > 0
    r0, r1, c0, c1 = crop_bounds(brain, signal | full["LV"], CROP_PAD_VOX)
    masks = {name: m[r0:r1, c0:c1] for name, m in full.items()}
    masks["Caudate"] = masks["CaH"] | masks["CaB"] | masks["CaT"]
    masks["brain"] = brain[r0:r1, c0:c1]
    cut = max(0, ann.shape[2] // 2 - c0)
    left = signal[r0:r1, c0:c1].copy()
    left[:, cut:] = False
    masks["signal_left"] = left
    dapi = mri_background(ref_plane[r0:r1, c0:c1], masks["brain"], masks["LV"])
    return {"res": float(res), "dapi": dapi, "masks": masks, "shape": dapi.shape[:2],
            "axis": axis, "cut": cut}


def build_slices(atlas):
    ap_mm, dv_mm = striatum_centroid_mm(atlas)
    out = OrderedDict()
    for y in sorted(LEVELS_MM, reverse=True):
        s = extract_slice(atlas, "coronal", float(ap_mm - y))
        s["level"], s["row_label"] = float(y), f"y = {y:+.0f} mm"
        out[f"coronal_y{y:+.0f}"] = s
    for z in sorted(LEVELS_MM, reverse=True):
        s = extract_slice(atlas, "axial", float(dv_mm - z))
        s["level"], s["row_label"] = float(z), f"z = {z:+.0f} mm"
        out[f"axial_z{z:+.0f}"] = s
    return out


def map_bins_to_mask(df, mask, axis):
    coords = np.argwhere(mask)
    if len(coords) == 0 or len(df) == 0:
        return np.array([]), np.array([])
    lim = {}
    for a in ("x", "y", "z"):
        lo, hi = df[f"{a}_ccf_mm"].quantile([0.02, 0.98])
        lim[a] = (float(lo), float(hi))
    rmin, cmin = coords.min(axis=0)
    rmax, cmax = coords.max(axis=0)
    x = df["x_ccf_mm"].to_numpy(dtype=float)
    nx = np.clip((x - lim["x"][0]) / max(lim["x"][1] - lim["x"][0], 1e-9), 0, 1)
    a = "y" if axis == "axial" else "z"
    v = df[f"{a}_ccf_mm"].to_numpy(dtype=float)
    nrow = np.clip((lim[a][1] - v) / max(lim[a][1] - lim[a][0], 1e-9), 0, 1)
    row = rmin + nrow * max(rmax - rmin, 1)
    col = cmin + nx * max(cmax - cmin, 1)
    if len(row) == 0:
        return row, col
    _, idx = cKDTree(coords.astype(float)).query(np.column_stack([row, col]), k=1)
    snapped = coords[idx]
    return snapped[:, 0].astype(float), snapped[:, 1].astype(float)


def splat(shape, row, col, ev, nc, mask, sigma, center):
    rr = np.rint(row).astype(int)
    cc = np.rint(col).astype(int)
    ok = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1]) & np.isfinite(ev) & np.isfinite(nc)
    field = np.zeros(shape, dtype=float)
    if not ok.any():
        return field
    nc_ok = np.clip(nc[ok], 0, None)
    dens = np.zeros(shape, dtype=float)
    np.add.at(dens, (rr[ok], cc[ok]), nc_ok)
    dens = gaussian_filter(dens, sigma)
    num = np.zeros(shape, dtype=float)
    np.add.at(num, (rr[ok], cc[ok]), ev[ok] * nc_ok)
    num = gaussian_filter(num, sigma)
    valid = mask & (dens > 0.05 * dens.max()) if dens.max() > 0 else np.zeros(shape, dtype=bool)
    if not valid.any():
        return field
    field[valid] = num[valid] / dens[valid]
    fill = mask & ~valid
    if fill.any():
        idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        field[fill] = field[tuple(idx)][fill]
    if center:
        field[mask] -= field[mask].mean()
    field[~mask] = 0.0
    return field


def mirror_to_right(a, cut):
    if cut <= 0 or cut >= a.shape[1]:
        return a
    out = a.copy()
    mirrored = np.fliplr(a[:, :cut])
    width = min(mirrored.shape[1], a.shape[1] - cut)
    if a.dtype == bool:
        out[:, cut:cut + width] = mirrored[:, :width] | out[:, cut:cut + width]
    else:
        out[:, cut:cut + width] = mirrored[:, :width]
    return out


def build_fields(slices, bins, mag_scale):
    fields = {}
    for key, s in slices.items():
        coord = "y_ccf_mm" if s["axis"] == "coronal" else "z_ccf_mm"
        slab = bins[np.abs(bins[coord] - s["level"]) <= SLAB_HALF_MM].copy()
        cut = s["cut"]
        structs = {}
        for name in STRUCTURES:
            m = s["masks"][name].copy()
            m[:, cut:] = False
            structs[name] = m
        s["structures"] = structs
        for i, group in enumerate(GROUPS):
            field = np.zeros(s["shape"], dtype=float)
            for name, regions in STRUCTURES.items():
                mask = structs[name]
                if not mask.any():
                    continue
                gdf = slab[slab["region"].astype(str).isin(regions)]
                if gdf.empty:
                    continue
                row, col = map_bins_to_mask(gdf, mask, s["axis"])
                ncell = gdf["n_cells"].to_numpy(dtype=float)
                sigma = SIGMA_PUTAMEN if name == "Pu" else SIGMA_OTHER
                f = splat(s["shape"], row, col, gdf[f"enr__{i}"].to_numpy(dtype=float), ncell, mask,
                          sigma, center=True)
                fv = np.abs(f[mask])
                fv = fv[np.isfinite(fv) & (fv > 0)]
                sc = float(np.percentile(fv, NORM_PCTILE)) if fv.size else 0.0
                if sc > 1e-9:
                    f = np.clip(f / sc, -1.0, 1.0)
                mag = splat(s["shape"], row, col, gdf[f"mag__{i}"].to_numpy(dtype=float), ncell, mask,
                            sigma, center=False)
                field += f * (MAG_FLOOR + (1.0 - MAG_FLOOR) * np.clip(mag / mag_scale, 0.0, 1.0))
            field[~s["masks"]["signal_left"]] = 0.0
            fields[(key, group)] = mirror_to_right(field, cut)
        s["structures_display"] = {n: mirror_to_right(m, cut) for n, m in structs.items()}
    return fields


def pad(a, h, w, fill):
    top, left = (h - a.shape[0]) // 2, (w - a.shape[1]) // 2
    bottom, right = h - a.shape[0] - top, w - a.shape[1] - left
    if top == bottom == left == right == 0:
        return a
    widths = ((top, bottom), (left, right)) + (((0, 0),) if a.ndim == 3 else ())
    return np.pad(a, widths, mode="constant", constant_values=fill)


def bbox_mm(mask, res):
    if mask is None or not mask.any():
        return None
    coords = np.argwhere(mask)
    r0, c0 = coords.min(axis=0)
    r1, c1 = coords.max(axis=0)
    x0, x1 = c0 * res, (c1 + 1) * res
    y0, y1 = r0 * res, (r1 + 1) * res
    return (x0, x1, y1, y0), ((x0 + x1) / 2.0, (y0 + y1) / 2.0), (x1 - x0, y1 - y0)


def equalize_canvases(slices, fields):
    h = max(s["shape"][0] for s in slices.values())
    w = max(s["shape"][1] for s in slices.values())
    for key, s in slices.items():
        res = s["res"]
        s["dapi"] = pad(s["dapi"], h, w, 1.0)
        s["masks"] = {n: pad(m, h, w, False) for n, m in s["masks"].items()}
        for k in ("structures", "structures_display"):
            s[k] = {n: pad(m, h, w, False) for n, m in s[k].items()}
        s["shape"] = (h, w)
        s["extent"] = (0, w * res, h * res, 0)
        for group in GROUPS:
            fields[(key, group)] = pad(fields[(key, group)], h, w, 0.0)
        striatum = None
        for n in ("Caudate", "Pu", "NAC"):
            m = s["masks"][n]
            if m.any():
                striatum = m if striatum is None else (striatum | m)
        brain = bbox_mm(s["masks"]["brain"], res)
        if brain is None:
            brain = ((0.0, w * res, h * res, 0.0), (w * res / 2.0, h * res / 2.0), (w * res, h * res))
        s["brain_bbox"], s["brain_centroid"], s["brain_extent"] = brain
        signal = bbox_mm(striatum, res)
        s["signal_centroid"], s["signal_extent"] = (signal[1], signal[2]) if signal else brain[1:]


def label_structures(ax, s, extent, labeled):
    callouts = []
    for name in s["structures_display"]:
        label = STRUCTURE_LABELS[name]
        m = s["structures"][name]
        if label in labeled or not m.any():
            continue
        d = distance_transform_edt(m)
        ri, ci = np.unravel_index(int(np.argmax(d)), m.shape)
        H, W = m.shape
        l, r, b, t = extent
        callouts.append((label, l + (ci + 0.5) / W * (r - l), t - (ri + 0.5) / H * (t - b)))
        labeled.add(label)
    callouts.sort(key=lambda c: c[2])
    slots = np.linspace(0.78, 0.22, len(callouts)) if len(callouts) > 1 else np.array([0.5])
    for (label, sx, sy), slot in zip(callouts, slots):
        ax.annotate(label, xy=(sx, sy), xycoords="data", xytext=(STRUCT_LABEL_X, float(slot)),
                    textcoords="axes fraction", fontsize=12, fontweight="bold", color=TEXT_COLOR,
                    ha="center", va="center", annotation_clip=False, zorder=7,
                    arrowprops=dict(arrowstyle="-", lw=0.8, color="#333333", shrinkA=2, shrinkB=3,
                                    connectionstyle="arc3,rad=0.0"))


def render(slices, fields, stem):
    keys = list(slices)
    n_cols = len(GROUPS)
    n_cor = sum(1 for k in keys if slices[k]["axis"] == "coronal")
    n_ax = len(keys) - n_cor
    equalize_canvases(slices, fields)
    coronal = [s for s in slices.values() if s["axis"] == "coronal"]
    max_w = max(s["signal_extent"][0] for s in slices.values())
    max_h = max(s["signal_extent"][1] for s in coronal)
    brain_h_cap = max(min(float(s["brain_extent"][1]) for s in coronal) - 1.0, 1.0)
    win_w = float(max_w) + 2.0 * 22.0
    win_h = min(float(max_h) / 0.50, brain_h_cap)
    panel_h_in = PANEL_W_IN * (win_h / max(win_w, 1e-6))

    n_block_rows = max(n_cor, n_ax)
    bottom_in = 2.2
    fig_h = panel_h_in * n_block_rows + 3.0 + bottom_in
    block_w = PANEL_W_IN * n_cols
    gutter = max(max(abs(ROW_LABEL_X), abs(STRUCT_LABEL_X)) * PANEL_W_IN + 0.9, 2.0, 1.8)
    fig_w = gutter + block_w + gutter + block_w + 0.5
    top = 1.0 - 3.0 / fig_h
    row_h = (top - bottom_in / fig_h) / n_block_rows
    cor_span = (gutter / fig_w, (gutter + block_w) / fig_w)
    ax_span = ((gutter + block_w + gutter) / fig_w, (gutter + block_w + gutter + block_w) / fig_w)
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    fig.patch.set_facecolor(BG_COLOR)
    gs_cor = fig.add_gridspec(n_cor, n_cols, left=cor_span[0], right=cor_span[1], top=top,
                              bottom=top - n_cor * row_h, wspace=0.10, hspace=0.22)
    gs_ax = fig.add_gridspec(n_ax, n_cols, left=ax_span[0], right=ax_span[1], top=top,
                             bottom=top - n_ax * row_h, wspace=0.10, hspace=0.22)
    axes = np.empty((len(keys), n_cols), dtype=object)
    for r in range(n_cor):
        for c in range(n_cols):
            axes[r, c] = fig.add_subplot(gs_cor[r, c])
    for r in range(n_ax):
        for c in range(n_cols):
            axes[n_cor + r, c] = fig.add_subplot(gs_ax[r, c])

    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    labeled, label_axis = set(), None
    for ri, key in enumerate(keys):
        s = slices[key]
        extent = s["extent"]
        render_mask = np.zeros(s["shape"], dtype=bool)
        for m in s["structures_display"].values():
            render_mask |= m
        for ci, group in enumerate(GROUPS):
            ax = axes[ri, ci]
            ax.set_facecolor(BG_COLOR)
            rgb = CMAP(norm(np.clip(fields[(key, group)], -1, 1)))[:, :, :3]
            composite = s["dapi"].copy()
            alpha = np.zeros(s["shape"], dtype=float)
            alpha[render_mask] = 0.95
            for c in range(3):
                composite[render_mask, c] = (composite[render_mask, c] * (1.0 - alpha[render_mask])
                                             + rgb[render_mask, c] * alpha[render_mask])
            ax.imshow(composite, extent=extent, aspect="equal", interpolation="lanczos",
                      resample=True, interpolation_stage="rgba")
            for m in s["structures_display"].values():
                if m.any():
                    ax.contour(gaussian_filter(m.astype(float), sigma=1.6), extent=extent,
                               levels=[0.5], colors="#222222", linewidths=1.0, origin="upper")
            if ci == 0:
                if s["axis"] != label_axis:
                    labeled, label_axis = set(), s["axis"]
                label_structures(ax, s, extent, labeled)
            if ri == 0 or ri == n_cor:
                ax.set_title(group, fontsize=28, fontweight="bold", color=TEXT_COLOR, pad=16,
                             linespacing=1.15)
            ax.set_xticks([])
            ax.set_yticks([])
            sc, bc = s["signal_centroid"], s["brain_centroid"]
            cx = 0.6 * sc[0] + 0.4 * bc[0]
            cy = 0.6 * sc[1] + 0.4 * bc[1]
            if s["axis"] == "axial":
                cy -= 0.25 * win_h
            x_lo, x_hi = cx - win_w / 2.0, cx + win_w / 2.0
            y_lo, y_hi = cy - win_h / 2.0, cy + win_h / 2.0
            b_left, b_right, b_bottom, b_top = s["brain_bbox"]
            if x_lo < b_left:
                x_hi += b_left - x_lo
                x_lo = b_left
            if x_hi > b_right:
                x_lo -= x_hi - b_right
                x_hi = b_right
            x_lo, x_hi = max(x_lo, b_left), min(x_hi, b_right)
            if y_lo < b_top:
                y_hi += b_top - y_lo
                y_lo = b_top
            if y_hi > b_bottom:
                y_lo -= y_hi - b_bottom
                y_hi = b_bottom
            y_lo, y_hi = max(y_lo, b_top), min(y_hi, b_bottom)
            ax.set_xlim(x_lo, x_hi)
            ax.set_ylim(y_hi, y_lo)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#222222")
                spine.set_linewidth(1.8)
        axes[ri, 0].text(ROW_LABEL_X, 0.5, s["row_label"], transform=axes[ri, 0].transAxes,
                         fontsize=34, color=TEXT_COLOR, va="center", ha="right", rotation=90,
                         fontweight="bold")

    y = 1.0 - 0.5 / fig_h
    for span, text in ((cor_span, "Coronal (y)"), (ax_span, "Axial (z)")):
        fig.text(sum(span) / 2.0, y, text, fontsize=BLOCK_LABEL_FS, color=TEXT_COLOR,
                 fontweight="bold", va="center", ha="center")
    for row in (n_cor - 1, len(keys) - 1):
        bl = axes[row, n_cols // 2].get_position()
        for frac, text in ((0.30, "L"), (0.50, "|"), (0.70, "R")):
            fig.text(bl.x0 + bl.width * frac, bl.y0 - 0.045, text, fontsize=36, color=TEXT_COLOR,
                     fontweight="bold", va="top", ha="center")

    cax = fig.add_axes([0.40, 0.090, 0.20, 0.013])
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[-1.0, 0.0, 1.0])
    cb.ax.set_xticklabels(["Depleted (-1)", "0", "Enriched (+1)"], fontsize=30, fontweight="bold",
                          color=TEXT_COLOR)
    cb.set_label("Subtype projection relative to other subtypes (column z-score)", fontsize=22,
                 color=TEXT_COLOR, fontweight="bold")
    cb.outline.set_edgecolor("#999999")
    cb.outline.set_linewidth(0.5)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=DPI, facecolor=BG_COLOR, edgecolor="none")
    plt.close(fig)


def main(panel):
    bins_name, stem = PANELS[panel]
    path = DATA / bins_name
    if not path.is_file():
        raise FileNotFoundError(f"missing input: {path}")
    from brainglobe_atlasapi import BrainGlobeAtlas

    configure_matplotlib()
    bins = pd.read_parquet(path)
    add_enrichment(bins)
    allv = np.concatenate([v[v > 0] for v in (bins[f"mag__{i}"].to_numpy(dtype=float)
                                              for i in range(len(GROUPS)))])
    mag_scale = float(np.percentile(allv, MAG_PCTILE)) if allv.size else 1.0
    slices = build_slices(BrainGlobeAtlas(ATLAS_NAME, check_latest=False))
    render(slices, build_fields(slices, bins, mag_scale), stem)
    print(f"  wrote {stem}.{{png,pdf}}")


if __name__ == "__main__":
    main(sys.argv[1])
