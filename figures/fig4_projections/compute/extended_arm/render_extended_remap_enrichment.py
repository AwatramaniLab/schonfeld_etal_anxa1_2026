"""Kamath cell-count-weighted subtype-group scores on the spatial bins."""
import numpy as np
import pandas as pd

KAMATH = {
    "Sox6:Tafa1": 5068, "Sox6:Arhgap28": 3386, "Sox6:Vcan": 2438, "Sox6:Tmem132d": 2233,
    "Sox6:Kcnmb2": 674, "Sox6:March3": 336,
    "Calb1:Ptprt": 1893, "Calb1:Sulf1": 1418, "Calb1:Sox6": 1123, "Calb1:Pde11a": 1101,
    "Calb1:Kctd8": 699, "Calb1:Gipr": 684, "Calb1:Ccdc192": 424, "Calb1:Lpar1": 359,
    "Calb1:Stac": 144, "Calb1:Chrm2": 68,
}


def _safe(subtype: str) -> str:
    return subtype.replace(":", "_")


def _group_bin_score(bins: pd.DataFrame, members: list[str]) -> np.ndarray:
    cols, w = [], []
    for m in members:
        col = f"score_{_safe(m)}"
        if col in bins.columns and m in KAMATH:
            cols.append(col)
            w.append(float(KAMATH[m]))
    if not cols:
        return np.zeros(len(bins), dtype=float)
    w = np.asarray(w, dtype=float)
    return (bins[cols].to_numpy() * w).sum(axis=1) / w.sum()

