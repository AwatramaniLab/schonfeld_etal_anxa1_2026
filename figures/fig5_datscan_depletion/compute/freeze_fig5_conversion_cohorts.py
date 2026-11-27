#!/usr/bin/env python
"""Assemble the prodromal phenoconversion cohort and the PD clinical follow-up cohort.

Run: PPMI_ROOT=/path/to/ppmi python figures/fig5_datscan_depletion/compute/freeze_fig5_conversion_cohorts.py
"""
import os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from conversion_paths import PRIVATE

PPMI = os.environ.get("PPMI_ROOT")
if not PPMI:
    raise RuntimeError("Set PPMI_ROOT to the authorized local PPMI data directory.")
SI, DEM, DER = f"{PPMI}/study_info", f"{PPMI}/demographics", f"{PPMI}/derived"
DS = f"{DER}/datscan_spatial"

anx = pd.read_parquet(f"{DS}/anxa1_putaminal_spatial.parquet")
anx = anx[anx.source == 'baseline'][['PATNO', 'anxa1put_L', 'anxa1put_R']]
rest = pd.read_parquet(f"{DS}/anxa_vs_nonanxa_putamen.parquet")
rest = rest[rest.source == 'baseline'][['PATNO', 'restput_L', 'restput_R']]
mat = pd.read_parquet(PRIVATE / "matched_putamen_sbr.parquet")

img = anx.merge(rest, on='PATNO', how='left').merge(mat, on='PATNO', how='left')
img['anxa1'] = (img.anxa1put_L + img.anxa1put_R) / 2
img['restput'] = (img.restput_L + img.restput_R) / 2

rec = pd.read_csv(f"{DER}/datscan_recon_cohort.csv", low_memory=False)
rec['scan_dt'] = pd.to_datetime(rec.baseline_date, errors='coerce')
img = img.merge(rec[['PATNO', 'cohort', 'scan_dt']], on='PATNO', how='left')

ps = pd.read_csv(f"{DEM}/Participant_Status_13Jul2026.csv", low_memory=False)
img = img.merge(ps[['PATNO', 'COHORT_DEFINITION', 'ENRLRBD']], on='PATNO', how='left')

dem = pd.read_csv(f"{DEM}/Demographics_13Jul2026.csv", low_memory=False).drop_duplicates('PATNO')
dem['birth'] = pd.to_datetime(dem.BIRTHDT, format='%m/%Y', errors='coerce')
img = img.merge(dem[['PATNO', 'birth', 'SEX']], on='PATNO', how='left')
img['age'] = (img.scan_dt - img.birth).dt.days / 365.25
img['sex'] = pd.to_numeric(img.SEX, errors='coerce')

xing = pd.read_csv(f"{SI}/Xing_Core_Lab_-_Quant_SBR_13Jul2026.csv", low_memory=False)
xing['dt'] = pd.to_datetime(xing.DATSCAN_DATE, format='%m/%Y', errors='coerce')
xing = xing.dropna(subset=['dt']).sort_values(['PATNO', 'dt'])
xk = {'PUTAMEN_REF_CWM': 'xing_put', 'POSCOMMISSURAL_PUTAMEN_REF_CWM': 'xing_postput',
      'STRIATUM_REF_CWM': 'xing_striatum'}


def nearest_xing(patno, scan_dt):
    """The Xing row whose DATSCAN_DATE is closest to this subject's baseline scan (month resolution)."""
    g = xing[xing.PATNO == patno]
    if not len(g) or pd.isna(scan_dt): return {v: np.nan for v in xk.values()}
    i = (g.dt - scan_dt).abs().idxmin()
    return {v: pd.to_numeric(xing.at[i, k], errors='coerce') for k, v in xk.items()}


xrows = [nearest_xing(p, d) for p, d in zip(img.PATNO, img.scan_dt)]
img = pd.concat([img.reset_index(drop=True), pd.DataFrame(xrows)], axis=1)

prd = pd.read_csv(f"{SI}/Primary_Research_Diagnosis_13Jul2026.csv", low_memory=False)
prd['dt'] = pd.to_datetime(prd.INFODT, format='%m/%Y', errors='coerce')
prd = prd.dropna(subset=['dt', 'PRIMDIAG']).sort_values(['PATNO', 'dt'])
prd['PRIMDIAG'] = pd.to_numeric(prd.PRIMDIAG, errors='coerce')

PD_CODES = [1]


def dx_summary(patno, scan_dt):
    """(prevalent_at_baseline, event, time_years) for one participant."""
    g = prd[prd.PATNO == patno]
    if not len(g) or pd.isna(scan_dt):
        return dict(prevalent=np.nan, event=np.nan, tyears=np.nan)
    scan_m = scan_dt.to_period('M')
    hit = g[g.PRIMDIAG.isin(PD_CODES)]
    prevalent = bool(len(hit) and (hit.dt.dt.to_period('M') <= scan_m).any())
    after = hit[hit.dt.dt.to_period('M') > scan_m]
    last = g.dt.max()
    if prevalent:
        return dict(prevalent=True, event=np.nan, tyears=np.nan)
    if len(after):
        return dict(prevalent=False, event=1, tyears=(after.dt.min() - scan_dt).days / 365.25)
    return dict(prevalent=False, event=0, tyears=(last - scan_dt).days / 365.25)


prod = img[img.COHORT_DEFINITION == 'Prodromal'].copy()

s = pd.DataFrame([dx_summary(p, d) for p, d in zip(prod.PATNO, prod.scan_dt)], index=prod.index)
prod['prevalent_pd'] = s.prevalent; prod['event_pd'] = s.event; prod['tyears_pd'] = s.tyears

surv = prod[(prod.prevalent_pd == False) & prod.tyears_pd.notna() & (prod.tyears_pd > 0)].copy()
need = ['anxa1', 'restput', 'putamen', 'postput', 'anxa1flat', 'xing_put', 'xing_postput', 'age', 'sex']
surv = surv.dropna(subset=need)
surv.to_parquet(PRIVATE / "cohort_phenoconversion.parquet", index=False)

u = pd.read_csv(f"{SI}/MDS-UPDRS_Part_III_13Jul2026.csv", low_memory=False)
u['dt'] = pd.to_datetime(u.INFODT, format='%m/%Y', errors='coerce')
u['NP3TOT'] = pd.to_numeric(u.NP3TOT, errors='coerce')
u = u.dropna(subset=['dt', 'NP3TOT'])
u = u[u.PDSTATE.isna() | (u.PDSTATE == 'OFF')]
u = u.merge(img[['PATNO', 'scan_dt', 'COHORT_DEFINITION']], on='PATNO', how='inner')
u['yrs'] = (u.dt - u.scan_dt).dt.days / 365.25
u = u[u.yrs >= -0.5]
u = u.sort_values(['PATNO', 'dt']).drop_duplicates(['PATNO', 'dt'])
eligible = u.groupby('PATNO').yrs.agg(lambda y: len(y) >= 3 and y.max() - y.min() >= 2)
prog = img[img.PATNO.isin(eligible[eligible].index)].dropna(subset=need)
prog.to_parquet(PRIVATE / "cohort_progression.parquet", index=False)
