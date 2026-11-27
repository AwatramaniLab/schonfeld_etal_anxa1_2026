#!/usr/bin/env python3
"""Five-fold stratified cross-validation of the HMoE on the mouse reference.

Run: make fig1-cv
"""

import sys, json, gc, shutil
import anndata as ad
import numpy as np
import scipy.sparse as sp
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from retrain_hmoe_sct_hybrid import (
    sct_transform, predict_unified, DATA_DIR, ARTIFACT_ROOT, MODEL_TEMPLATE,
)
from eval_unified_heldout_mouse import build_bundle, metrics
from awatramani_lab.moe.v4.pipelines import train_v4_improved

SEED = 42
N_SPLITS = 5
RAW_TMP = ARTIFACT_ROOT / "work" / "cv_raw"
SCT_TMP = ARTIFACT_ROOT / "work" / "cv_sct"
OUT_JSON = ARTIFACT_ROOT / "cv5_metrics_mouse.json"


def main():
    meta = json.loads(MODEL_TEMPLATE.read_text())
    EXCL = set(meta.get("excluded_leaves", []))

    mouse = ad.read_h5ad(DATA_DIR / "Mouse" / "Mouse_LRRK2_Dopamine.h5ad")
    y = mouse.obs["subtype"].values.astype(str)
    gene_names = list(mouse.var_names)
    X = mouse.X.toarray() if sp.issparse(mouse.X) else np.asarray(mouse.X)
    X = np.asarray(X, dtype=np.float32)
    del mouse; gc.collect()

    valid = np.where(~np.isin(y, list(EXCL)))[0]
    Xv, yv = X[valid].copy(), y[valid]
    del X; gc.collect()

    common = dict(gene_names=gene_names, topk=200, height_train=8, seed=SEED,
                  excluded_leaves=meta.get("excluded_leaves", []), root_key=meta["root_key"])

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    fold_metrics = []
    leaves_ref = None
    oof_P = None

    for tr, te in skf.split(np.arange(len(yv)), yv):
        for d in (RAW_TMP, SCT_TMP):
            shutil.rmtree(d, ignore_errors=True)
        train_v4_improved(Xv[tr], yv[tr], meta["tree"], out_dir=str(RAW_TMP),
                          model_hyperparams={"C": 1.0}, **common)
        Xsct = sct_transform(Xv[tr])
        train_v4_improved(Xsct, yv[tr], meta["tree"], out_dir=str(SCT_TMP),
                          model_hyperparams={"C": 0.1}, **common)
        del Xsct; gc.collect()

        bundle = build_bundle(meta, RAW_TMP, SCT_TMP)
        leaves = bundle["leaves"]
        if leaves_ref is None:
            leaves_ref = leaves
            oof_P = np.zeros((len(yv), len(leaves)), dtype=float)
        else:
            assert leaves == leaves_ref, "leaf order changed across folds!"
        P = predict_unified(bundle, Xv[te])["P_sub"]
        oof_P[te] = P
        fold_metrics.append(metrics(yv[te], P, leaves))
        del bundle, P; gc.collect()

    scalar_keys = [k for k in fold_metrics[0] if k != "per_class"]
    agg = {k: {"mean": float(np.mean([fm[k] for fm in fold_metrics])),
               "std": float(np.std([fm[k] for fm in fold_metrics]))} for k in scalar_keys}

    pc_keys = list(fold_metrics[0]["per_class"][leaves_ref[0]].keys())
    per_class_agg = {leaf: {pk: {
        "mean": float(np.mean([fm["per_class"][leaf][pk] for fm in fold_metrics])),
        "std": float(np.std([fm["per_class"][leaf][pk] for fm in fold_metrics])),
    } for pk in pc_keys} for leaf in leaves_ref}

    pooled = metrics(yv, oof_P, leaves_ref)
    pooled.pop("per_class")

    out = {
        "description": "5-fold stratified CV (seed 42) of the HMoE on mouse reference in-model "
                       "cells; each cell is predicted once out-of-fold. Rate metrics are "
                       "one-vs-rest per leaf, macro or support-weighted.",
        "n_splits": N_SPLITS, "seed": SEED, "n_cells": int(len(yv)),
        "excluded_leaves": sorted(EXCL),
        "mean_std_across_folds": agg,
        "per_class_mean_std": per_class_agg,
        "pooled_out_of_fold": pooled,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))

    for d in (RAW_TMP, SCT_TMP):
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
