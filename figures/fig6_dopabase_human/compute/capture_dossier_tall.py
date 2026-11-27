#!/usr/bin/env python3
"""Capture the CACNA1G target dossier in one tall viewport.

Run: python figures/fig6_dopabase_human/compute/capture_dossier_tall.py
"""
import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent / "frozen"
VIEWPORT = {"width": 1680, "height": 2600}
DSF = 4

MENU = """
() => { const o=[]; const w=r=>{for(const e of r.querySelectorAll('.bk-menu > *')){const t=(e.innerText||'').trim(); if(t)o.push(t);}
  for(const e of r.querySelectorAll('*')) if(e.shadowRoot) w(e.shadowRoot);}; w(document); return o; }
"""


def assert_not_blank(path, min_ink=0.005, bands=8):
    """Raise if any horizontal band of a capture is blank."""
    import numpy as np
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    a = np.asarray(Image.open(path).convert("L"))
    h = a.shape[0]
    dead = [i for i in range(bands)
            if (a[i * h // bands:(i + 1) * h // bands] < 250).mean() < min_ink]
    if dead:
        raise RuntimeError(
            f"{Path(path).name}: bands {dead} of {bands} are blank -- the capture was "
            f"truncated by the renderer ({a.shape[1]}x{h}px). Lower DSF or the viewport.")


def omni(pg, q, pre):
    box = pg.locator("input[placeholder='gene or drug…']").first
    box.scroll_into_view_if_needed(); box.click(); box.fill("")
    pg.wait_for_timeout(300); box.type(q, delay=90)
    for _ in range(16):
        pg.wait_for_timeout(500)
        hit = [t for t in pg.evaluate(MENU) if t.upper().startswith(pre)]
        if hit:
            pg.get_by_text(hit[0], exact=True).first.click()
            pg.wait_for_timeout(14_000)
            return hit[0]
    raise RuntimeError(f"omni {q!r}: no {pre}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:5012/app")
    a = ap.parse_args()
    with sync_playwright() as p:
        b = p.chromium.launch()
        ctx = b.new_context(viewport=VIEWPORT, device_scale_factor=DSF)
        ctx.add_init_script(
            "try{for(const v of ['v1','v2','v3'])"
            "localStorage.setItem('dopabase_tour_'+v, String(Date.now()));}catch(e){}"
        )
        pg = ctx.new_page()
        pg.goto(a.url, wait_until="networkidle", timeout=180_000)
        pg.wait_for_timeout(16_000)
        pg.evaluate(
            "()=>{const s=document.querySelector('.tour-skip'); if(s) s.click();"
            "document.querySelectorAll('.tour-pop,.tour-ring').forEach(e=>e.remove());}"
        )
        pg.wait_for_timeout(500)
        pg.locator("div.bk-tab", has_text="FDA Drug Target Atlas").first.click()
        pg.wait_for_timeout(24_000)
        sels = pg.locator("select")
        for i in range(sels.count()):
            s = sels.nth(i)
            try:
                if s.is_visible() and "Anxa1" in s.locator("option").all_text_contents():
                    s.select_option(label="Anxa1"); pg.wait_for_timeout(14_000); break
            except Exception:                       # noqa: BLE001
                pass
        omni(pg, "CACNA1G", "GENE")
        pg.mouse.move(4, 4); pg.wait_for_timeout(900)
        p_ = FROZEN / "F_dossier_tall.png"
        pg.screenshot(path=str(p_))
        assert_not_blank(p_)
        b.close()


if __name__ == "__main__":
    main()
