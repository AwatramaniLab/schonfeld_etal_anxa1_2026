#!/usr/bin/env python
"""Unit test for cox_fit.

Run: python -m pytest figures/fig5_datscan_depletion/compute/test_survutil.py
"""
import numpy as np
import pandas as pd
from survutil import cox_fit


def partial_loglik(time, event, lp):
    time = np.asarray(time, float); event = np.asarray(event, int); lp = np.asarray(lp, float)
    mx = lp.max(); ex = np.exp(lp - mx)
    total = 0.0
    for t in np.unique(time[event == 1]):
        died = (time == t) & (event == 1)
        rsum = ex[time >= t].sum()
        if rsum <= 0: continue
        total += (lp[died] - mx).sum() - died.sum() * np.log(rsum)
    return float(total)


def test_cox_fit_maximizes_partial_likelihood():
    rng = np.random.default_rng(7)
    n = 300
    x = rng.normal(size=n); tt = rng.exponential(np.exp(-0.5 * x)); ee = rng.binomial(1, 0.7, n)
    df = pd.DataFrame(dict(t=tt, e=ee, x=x))
    m = cox_fit(df, ['x'], 't', 'e')
    b = float(m.params[0])
    assert abs(partial_loglik(tt, ee, b * x) - float(m.llf)) < 1e-6
    for off in (-0.3, -0.1, 0.1, 0.3):
        assert partial_loglik(tt, ee, (b + off) * x) < partial_loglik(tt, ee, b * x)
