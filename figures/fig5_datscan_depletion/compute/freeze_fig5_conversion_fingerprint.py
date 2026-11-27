#!/usr/bin/env python
"""Baseline SBR per participant in each DA-subtype projection-family territory.

Run: PPMI_ROOT=/path/to/ppmi python figures/fig5_datscan_depletion/compute/freeze_fig5_conversion_fingerprint.py
"""
import os, pandas as pd, nibabel as nib, warnings; warnings.filterwarnings('ignore')
from nilearn import image
from joblib import Parallel, delayed
from conversion_paths import PRIVATE

PPMI = os.environ.get("PPMI_ROOT")
if not PPMI:
    raise RuntimeError("Set PPMI_ROOT to the authorized local PPMI data directory.")
DS = f"{PPMI}/derived/datscan_spatial"; FSLP = f"{PPMI}/derived/av133_spatial/mni152_fsl_2mm.nii.gz"

fsl = nib.load(FSLP); aff = fsl.affine
osgk = image.resample_to_img(f"{DS}/osgk_striatum.nii.gz", fsl, interpolation='nearest').get_fdata().astype(int)
STR = osgk > 0

FAM = ['anxa1', 'sox6', 'calb1']
Wm = {f: nib.load(f"{DS}/subtype_weight_{f}_fsl.nii.gz").get_fdata() for f in FAM}
SPEC = {f"{f}_str": Wm[f] * STR for f in FAM}
SPEC["striatum"] = STR.astype(float)

CACHE = PRIVATE / "family_terr_sbr.parquet"
prog = pd.read_parquet(PRIVATE / "cohort_progression.parquet")
surv = pd.read_parquet(PRIVATE / "cohort_phenoconversion.parquet")
need = sorted(set(prog.PATNO) | set(surv.PATNO))

if not os.path.exists(CACHE):
    masks = {k: (w > 0, w[w > 0]) for k, w in SPEC.items()}

    def one(p):
        try: v = nib.load(f"{DS}/fpcit_mni/{p}_suvr.nii.gz").get_fdata() - 1.0
        except Exception: return None
        r = {"PATNO": p}
        for k, (m, w) in masks.items():
            r[k] = float((v[m] * w).sum() / w.sum())
        return r
    rows = Parallel(n_jobs=8)(delayed(one)(p) for p in need)
    pd.DataFrame([r for r in rows if r]).to_parquet(CACHE, index=False)
