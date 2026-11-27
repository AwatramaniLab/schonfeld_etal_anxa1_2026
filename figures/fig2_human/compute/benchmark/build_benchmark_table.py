#!/usr/bin/env python3
"""Merge the per-method benchmark scores into benchmark_fair_accuracy.csv.

Run: python build_benchmark_table.py
"""
from os import environ
from pathlib import Path
import pandas as pd

FROZEN = Path(__file__).resolve().parents[2] / "frozen"
RESULTS = Path(environ.get("BENCHMARK_RESULTS_DIR", FROZEN / "benchmark"))
METRICS = ["ROC-AUC", "Accuracy"]

SOURCES = {
    "hmoe.csv": {
        "HMoE": ("HMoE", "inductive", "HMoE (Ours)"),
    },
    "classical.csv": {
        "Logistic Regression": ("LogReg", "inductive", "Classical ML"),
        "Linear SVM": ("Linear SVM", "inductive", "Classical ML"),
        "Random Forest": ("Random Forest", "inductive", "Classical ML"),
        "Decision Tree (CART)": ("CART", "inductive", "Classical ML"),
        "Gaussian NB": ("Naive Bayes", "inductive", "Classical ML"),
        "MLP": ("MLP", "inductive", "Classical ML"),
        "KNN (k=15, PCA, transductive)": ("KNN (PCA)", "transductive", "KNN Transfer"),
        "Harmony + KNN (transductive)": ("Harmony+KNN", "transductive", "KNN Transfer"),
    },
    "singlecellnet.csv": {
        "SingleCellNet": ("SingleCellNet", "inductive", "Bioinformatics methods"),
    },
    "scvi_scanvi.csv": {
        "scANVI (transductive)": ("scANVI", "transductive", "Bioinformatics methods"),
        "scVI + KNN (transductive)": ("scVI+KNN", "transductive", "Bioinformatics methods"),
    },
    "scgpt.csv": {
        "scGPT + LR (inductive)": ("scGPT+LR", "inductive", "Foundation Model"),
        "scGPT + KNN (transductive)": ("scGPT+KNN", "transductive", "Foundation Model"),
    },
}

rows = []
for filename, methods in SOURCES.items():
    scores = pd.read_csv(RESULTS / filename).set_index("Method")
    for key, (display, protocol, category) in methods.items():
        rows.append({"Method": display,
                     **{m: float(scores.loc[key, m]) for m in METRICS},
                     "protocol": protocol, "category": category})

df = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
assert len(df) == 14 and df["Method"].is_unique
df.to_csv(FROZEN / "benchmark_fair_accuracy.csv", index=False)
