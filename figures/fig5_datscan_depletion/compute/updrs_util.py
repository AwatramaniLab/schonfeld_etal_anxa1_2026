#!/usr/bin/env python
"""MDS-UPDRS item sanitizing and Part III item sets."""
import numpy as np
import pandas as pd

ITEM_MAX = 4


def sanitize_items(df, cols):
    """Return a copy of df[cols] numeric, with out-of-range codes (101 etc.) set to NaN."""
    out = df[cols].apply(pd.to_numeric, errors='coerce')
    return out.where((out >= 0) & (out <= ITEM_MAX))


def item_score(df, cols, min_frac=1.0):
    """Sum of a sanitised item set."""
    v = sanitize_items(df, cols)
    n_ok = v.notna().sum(axis=1)
    need = int(np.ceil(min_frac * len(cols)))
    return v.sum(axis=1).where(n_ok >= need)


BRADY_R = ["NP3RIGRU", "NP3RIGRL", "NP3FTAPR", "NP3HMOVR", "NP3PRSPR", "NP3TTAPR", "NP3LGAGR"]
BRADY_L = ["NP3RIGLU", "NP3RIGLL", "NP3FTAPL", "NP3HMOVL", "NP3PRSPL", "NP3TTAPL", "NP3LGAGL"]
BRADY = BRADY_R + BRADY_L + ["NP3RIGN"]
RTREM = ["NP3RTALJ", "NP3RTALL", "NP3RTALU", "NP3RTARL", "NP3RTARU", "NP3RTCON"]
ATREM = ["NP3PTRML", "NP3PTRMR", "NP3KTRML", "NP3KTRMR"]
