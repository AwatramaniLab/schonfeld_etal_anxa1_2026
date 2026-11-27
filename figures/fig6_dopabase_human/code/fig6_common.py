#!/usr/bin/env python3
"""Shared paths, fonts, and crop helpers for the Figure 6 render scripts."""
import sys
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

HERE = Path(__file__).resolve().parent
FIGDIR = HERE.parent
FROZEN = FIGDIR / "frozen"
OUTPUT = FIGDIR / "output"
PANELS = OUTPUT / "panels"
PANELS.mkdir(parents=True, exist_ok=True)

def _find_common():
    for _anc in [FIGDIR, *FIGDIR.parents]:
        _cand = _anc / "common"
        if (_cand / "figio.py").is_file():
            return _cand
    return None


_COMMON = _find_common()
if _COMMON is not None:
    sys.path.insert(0, str(_COMMON))
import figio  # noqa: F401

MM_PER_IN = 25.4
def _capture_dsf(default=4):
    try:
        import json as _json
        return int(_json.loads((FROZEN / "capture_manifest.json").read_text())
                   .get("device_scale_factor", default))
    except Exception:                                # noqa: BLE001
        return default


DSF = _capture_dsf()

PANEL_DPI = 700


def crop(state, box, name, panel_mm=None):
    """Crop a captured state."""
    src = Image.open(FROZEN / f"{state}.png")
    x, y, w, h = (int(round(v * DSF)) for v in box)
    x, y = max(0, x), max(0, y)
    w, h = min(w, src.width - x), min(h, src.height - y)
    out = src.crop((x, y, x + w, y + h))
    if panel_mm:
        (PANELS / f"{name}.native.png").parent.mkdir(parents=True, exist_ok=True)
        out.save(PANELS / f"{name}.native.png")
        exact_px = int(round(PANEL_DPI * panel_mm / MM_PER_IN))
        if out.width != exact_px:
            out = out.resize((exact_px, max(1, round(out.height * exact_px / out.width))),
                             Image.LANCZOS)
    p = PANELS / f"{name}.png"
    out.save(p)
    print(f"  wrote {p.name}")
    return out
