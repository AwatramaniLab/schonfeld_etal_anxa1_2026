"""Logistic-regression child classifiers for the HMoE gates."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np


def _subset_by_idx(X: np.ndarray, gene_idx: Optional[Sequence[int]]) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if gene_idx is None:
        return X
    idx = np.asarray(list(gene_idx), dtype=int)
    if idx.size == 0:
        return X
    return X[:, idx]


def _validate_checkpoint(obj: Any, path: str = "root") -> None:
    """Check that a checkpoint holds only primitive values, arrays and tensors."""
    import torch

    if isinstance(obj, (str, int, float, bool, np.generic, np.ndarray, torch.Tensor)) or obj is None:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"Unsafe key type at {path}: {type(k)}")
            _validate_checkpoint(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _validate_checkpoint(v, f"{path}[{i}]")
        return
    raise TypeError(f"Unsafe object at {path}: {type(obj)}")


def train_child_model(
    X: np.ndarray,
    y: np.ndarray,
    gene_idx: Sequence[int],
    seed: int,
    hyperparams: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fit an L2-regularized, class-balanced logistic regression for one child branch."""
    from sklearn.linear_model import LogisticRegression

    hyperparams = hyperparams or {}
    X = _subset_by_idx(X, gene_idx)
    y = np.asarray(y, dtype=int).reshape(-1)
    clf = LogisticRegression(
        penalty="l2",
        C=float(hyperparams.get("C", 1.0)),
        solver="lbfgs",
        max_iter=500,
        class_weight="balanced",
        random_state=seed,
    )
    clf.fit(X, y)
    return {
        "kind": "logreg",
        "weights": np.asarray(clf.coef_, dtype=float).reshape(-1).astype(np.float32),
        "bias": float(np.asarray(clf.intercept_, dtype=float).reshape(-1)[0]),
        "gene_idx": list(gene_idx),
        "input_dim": int(X.shape[1]),
    }


def predict_child_logits(
    model_bundle: Dict[str, Any],
    X: np.ndarray,
    *,
    gene_idx: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Return the logistic-regression logits of one child classifier."""
    use_idx = list(gene_idx) if gene_idx is not None else (model_bundle.get("gene_idx") or [])
    X_use = _subset_by_idx(X, use_idx)
    weights = np.asarray(model_bundle["weights"], dtype=float).reshape(-1)
    bias = float(np.asarray(model_bundle.get("bias", 0.0)).reshape(-1)[0])
    if X_use.shape[1] != weights.shape[0]:
        raise ValueError("logreg weights do not match feature dimension")
    return X_use @ weights + bias


def save_child_model(model_bundle: Dict[str, Any], path: str | Path) -> None:
    """Save a child classifier as a state_dict-only checkpoint."""
    import torch

    bundle = {
        "format": "state_dict",
        "format_version": 1,
        "state_dict": dict(model_bundle),
        "meta": {"kind": model_bundle.get("kind", "")},
    }
    _validate_checkpoint(bundle)
    torch.save(bundle, str(path))


def load_child_model(path: str | Path) -> Dict[str, Any]:
    """Load a child classifier checkpoint."""
    import torch

    obj = torch.load(str(path), map_location=torch.device("cpu"), weights_only=False)
    _validate_checkpoint(obj)
    if not isinstance(obj, dict) or "state_dict" not in obj:
        raise ValueError("Expected a state_dict-only checkpoint")
    return obj["state_dict"]
