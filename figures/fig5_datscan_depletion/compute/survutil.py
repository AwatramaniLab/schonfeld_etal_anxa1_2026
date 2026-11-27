#!/usr/bin/env python
"""Cox proportional-hazards fit used by the conversion scripts."""
from statsmodels.duration.hazard_regression import PHReg


def cox_fit(df, cols, tcol, ecol):
    """Cox PH (Efron ties) on the given columns."""
    X = df[cols].to_numpy(float)
    return PHReg(df[tcol].to_numpy(float), X, status=df[ecol].to_numpy(int), ties='efron').fit()
