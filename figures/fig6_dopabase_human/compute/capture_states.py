#!/usr/bin/env python3
"""Capture the Figure 6 panel states from a running DopaBase Human server.

Run: python figures/fig6_dopabase_human/compute/capture_states.py
"""
import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent / "frozen"
FROZEN.mkdir(parents=True, exist_ok=True)

VIEWPORT = {"width": 1680, "height": 1500}
DSF = 4
SETTLE_PAGE = 14_000
SETTLE_TAB = 22_000
SETTLE_VIEW = 14_000

FOCAL_POPULATION = "Anxa1"

EXPRESSION_SCALE = ("Imputed", "ALRA (Imputed)")
GENE_COLORSCALE_PREFS = ("Cool-warm", "coolwarm", "RdBu_r")

MENU_ITEMS = """
() => { const o=[]; const w=(r)=>{ for(const e of r.querySelectorAll('.bk-menu > *')){const t=(e.innerText||'').trim(); if(t) o.push(t);}
  for(const e of r.querySelectorAll('*')) if(e.shadowRoot) w(e.shadowRoot); }; w(document); return o; }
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


class Session:
    def __init__(self, pg):
        self.pg = pg
        self.manifest = {"viewport": VIEWPORT, "device_scale_factor": DSF,
                         "focal_population": FOCAL_POPULATION}

    def _park_cursor(self):
        """Move the pointer to the top-left corner."""
        self.pg.mouse.move(4, 4)

    def shot(self, name):
        self._park_cursor()
        self.pg.wait_for_timeout(700)
        p = FROZEN / f"{name}.png"
        self.pg.screenshot(path=str(p))
        assert_not_blank(p)
        self._park_cursor()

    def tab(self, text, settle=SETTLE_TAB):
        self.pg.locator("div.bk-tab", has_text=text).first.click()
        self.pg.wait_for_timeout(settle)

    def button(self, text, settle=8_000):
        b = self.pg.get_by_role("button", name=text, exact=True).first
        b.scroll_into_view_if_needed()
        b.click()
        self.pg.wait_for_timeout(settle)

    def reveal(self, text, settle=2_500):
        """Scroll the first VISIBLE element containing `text` into view."""
        self._park_cursor()
        loc = self.pg.get_by_text(text, exact=False)
        for i in range(min(loc.count(), 12)):
            el = loc.nth(i)
            try:
                if not el.is_visible():
                    continue
                el.scroll_into_view_if_needed(timeout=8_000)
                self.pg.wait_for_timeout(settle)
                return True
            except Exception:                        # noqa: BLE001
                continue
        return False

    def to_top(self):
        """Scroll every scrollable container back to the top, from JavaScript."""
        self.pg.evaluate("""() => {
            const scrollAll = (root) => {
                for (const el of root.querySelectorAll('*')) {
                    if (el.scrollHeight > el.clientHeight + 4) el.scrollTop = 0;
                    if (el.shadowRoot) scrollAll(el.shadowRoot);
                }
            };
            window.scrollTo(0, 0);
            scrollAll(document);
        }""")
        self.pg.wait_for_timeout(2_000)

    def _select_by_options(self, wanted, must_contain=()):
        """Find the visible <select> offering `wanted` and choose it."""
        sels = self.pg.locator("select")
        for i in range(sels.count()):
            s = sels.nth(i)
            try:
                if not s.is_visible():
                    continue
                opts = s.locator("option").all_text_contents()
            except Exception:                        # noqa: BLE001
                continue
            if all(m in opts for m in must_contain):
                for w in ([wanted] if isinstance(wanted, str) else wanted):
                    if w in opts:
                        s.scroll_into_view_if_needed()
                        s.select_option(label=w)
                        self.pg.wait_for_timeout(6_000)
                        return w
        return None

    def set_expression_scale(self, label):
        return self._select_by_options(label, must_contain=("Raw", "Normalized"))

    def set_gene_colorscale(self, prefs):
        """Choose the first available gene colorscale."""
        return self._select_by_options(list(prefs))

    def set_focal_population(self, name):
        """Pick the focal population by finding the VISIBLE <select> that offers it."""
        sels = self.pg.locator("select")
        for i in range(sels.count()):
            s = sels.nth(i)
            try:
                if not s.is_visible():
                    continue
                opts = s.locator("option").all_text_contents()
            except Exception:                        # noqa: BLE001
                continue
            if name in opts and "Sox6" in opts:
                s.scroll_into_view_if_needed()
                s.select_option(label=name)
                self.pg.wait_for_timeout(SETTLE_VIEW)
                return
        raise RuntimeError(f"no visible <select> offering {name!r}")

    def omni(self, query, want_prefix):
        """Search the gene-or-drug box and pick the first option starting with want_prefix."""
        box = self.pg.locator("input[placeholder='gene or drug…']").first
        box.scroll_into_view_if_needed()
        box.click()
        box.fill("")
        self.pg.wait_for_timeout(300)
        box.type(query, delay=90)
        for _ in range(16):
            self.pg.wait_for_timeout(500)
            hit = [t for t in self.pg.evaluate(MENU_ITEMS)
                   if t.upper().startswith(want_prefix.upper())]
            if hit:
                self.pg.get_by_text(hit[0], exact=True).first.click()
                self.pg.wait_for_timeout(SETTLE_VIEW)
                return hit[0]
        raise RuntimeError(f"omni {query!r}: no {want_prefix} option "
                           f"(saw {self.pg.evaluate(MENU_ITEMS)[:6]})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:5012/app")
    args = ap.parse_args()

    with sync_playwright() as p:
        b = p.chromium.launch()
        ctx = b.new_context(viewport=VIEWPORT, device_scale_factor=DSF)
        ctx.add_init_script(
            "try{for(const v of ['v1','v2','v3'])"
            "localStorage.setItem('dopabase_tour_'+v, String(Date.now()));}catch(e){}"
        )
        pg = ctx.new_page()
        s = Session(pg)
        pg.goto(args.url, wait_until="networkidle", timeout=180_000)
        pg.wait_for_timeout(SETTLE_PAGE)
        pg.evaluate(
            "()=>{const s=document.querySelector('.tour-skip'); if(s) s.click();"
            "document.querySelectorAll('.tour-pop,.tour-ring').forEach(e=>e.remove());}"
        )
        pg.wait_for_timeout(500)

        s.shot("A_umap_hmoe")

        s.tab("FDA Drug Target Atlas")
        s.set_focal_population(FOCAL_POPULATION)
        s.reveal("STEP 1")
        s.reveal("Disease liability across dopamine subtypes")
        s.reveal("FDA-drug targets ranked by selectivity")
        s.shot("B3_fda_step3")

        s.to_top()
        s.tab("Disease Risk (scDRS)", settle=18_000)
        s.button("Heatmap", settle=14_000)
        s.reveal("scDRS trait")
        s.shot("C_scdrs_heatmap")

        s.to_top()
        s.tab("FDA Drug Target Atlas")
        s.manifest["expression_scale"] = s.set_expression_scale(EXPRESSION_SCALE)
        s.manifest["drug_option"] = s.omni("ethosux", "DRUG")
        s.manifest["gene_colorscale"] = s.set_gene_colorscale(GENE_COLORSCALE_PREFS)
        s.to_top()
        s.shot("D1_drug_umap")

        mpath = FROZEN / "capture_manifest.json"
        mpath.write_text(json.dumps(s.manifest, indent=1))
        b.close()


if __name__ == "__main__":
    main()
