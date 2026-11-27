"""Confidence threshold for HMoE subtype predictions."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.mixture import GaussianMixture


def compute_prediction_uncertainty(P_sub: np.ndarray) -> Dict[str, Any]:
    """Flag cells whose top subtype probability falls below the midpoint of a two-component Gaussian mixture."""
    confidence = np.asarray(P_sub, dtype=np.float64).max(axis=1)
    gm = GaussianMixture(n_components=2, random_state=0)
    gm.fit(confidence.reshape(-1, 1))
    means = np.sort(gm.means_.ravel())
    threshold = float((means[0] + means[1]) / 2.0)
    return {
        "confidence": confidence,
        "threshold": threshold,
        "uncertain_mask": confidence < threshold,
    }
