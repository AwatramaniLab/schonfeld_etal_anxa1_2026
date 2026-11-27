#!/usr/bin/env python
"""Export the Salmani per-cell HMoE predictions and author annotations used by Figure 1.

Run: python build_salmani_percell.py
"""
from __future__ import annotations

import shutil
from os import environ
from pathlib import Path

import anndata as ad
import pandas as pd

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent / "frozen"
MANUSCRIPT = Path(environ["M2H_SOURCE_ROOT"])
SALMANI = MANUSCRIPT / "Data" / "Mouse" / "YaghmaeianSalmani"

SRC = SALMANI / "YaghmaeianSalmani_authorDA_predicted.h5ad"
OUT_CANONICAL = SALMANI / "YaghmaeianSalmani_percell_gad2allowed.parquet"
OUT_FROZEN = FROZEN / "YaghmaeianSalmani_percell_gad2allowed.parquet"

ANNOT_CANONICAL = SALMANI / "salmani_author_annotations.parquet"
ANNOT_FROZEN = FROZEN / "salmani_author_annotations.parquet"
ANNOT_COLUMNS = ["barcode", "celltype", "territory", "neighborhood",
                 "umap_x", "umap_y", "expr_Anxa1"]

N_CELLS_EXPECTED = 24_178
FAMILIES_EXPECTED = {"Sox6", "Calb1", "Gad2"}
COLUMNS = ["barcode", "animal", "condition",
           "pred_subtype", "pred_family", "territory", "neighborhood"]


def build() -> pd.DataFrame:
    if not SRC.is_file():
        raise SystemExit(f"ERROR: missing input {SRC}")
    obs = ad.read_h5ad(SRC, backed="r").obs

    if len(obs) != N_CELLS_EXPECTED:
        raise SystemExit(f"ERROR: expected {N_CELLS_EXPECTED} cells, got {len(obs)}")

    out = pd.DataFrame({
        "barcode": obs.index.astype(str),
        "animal": obs["animal"].astype(str).values,
        "condition": obs["condition"].astype(str).values,
        "pred_subtype": obs["pred_subtype"].astype(str).values,
        "pred_family": obs["pred_family"].astype(str).values,
        "territory": obs["territory"].astype(str).values,
        "neighborhood": obs["neighborhood"].astype(str).values,
    })[COLUMNS]

    fams = set(out["pred_family"].unique())
    if fams != FAMILIES_EXPECTED:
        raise SystemExit(f"ERROR: expected families {sorted(FAMILIES_EXPECTED)}, got {sorted(fams)}")
    if out["barcode"].duplicated().any():
        raise SystemExit("ERROR: duplicate barcodes")
    return out


def main() -> None:
    out = build()
    out.to_parquet(OUT_CANONICAL, index=False)
    FROZEN.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_CANONICAL, OUT_FROZEN)
    pd.read_parquet(ANNOT_CANONICAL, columns=ANNOT_COLUMNS).to_parquet(ANNOT_FROZEN, index=False)


if __name__ == "__main__":
    main()
