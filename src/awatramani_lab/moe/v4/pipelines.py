"""HMoE training: one logistic-regression expert per child branch at each internal node."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from .child_models import save_child_model, train_child_model
from .hierarchy import height_partitions, node_to_leaves_from_subtype_paths, walk_paths
from .routing_spec import EXCLUDED_LEAVES


def _safe_id(value: str) -> str:
    return str(value).replace("|", "__").replace(":", "_").replace("/", "_")


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.maximum(exp_x.sum(axis=1, keepdims=True), 1e-12)


def _prune_tree_to_leaves(tree: Dict[str, Any], allowed_leaves: Iterable[str], *, root_key: str) -> Dict[str, Any]:
    allowed = set(allowed_leaves)

    def _prune(sub: Any) -> Any:
        if isinstance(sub, list):
            return [leaf for leaf in sub if leaf in allowed]
        if isinstance(sub, dict):
            out: Dict[str, Any] = {}
            for key, child in sub.items():
                pruned = _prune(child)
                if isinstance(pruned, list) and not pruned:
                    continue
                if isinstance(pruned, dict) and not pruned:
                    continue
                if pruned is None:
                    continue
                out[key] = pruned
            return out
        return None

    pruned = _prune(tree[root_key])
    return {root_key: pruned or {}}


def _iter_node_paths(subtree: Any, path: List[str]):
    yield path, subtree
    if isinstance(subtree, dict):
        for key, child in subtree.items():
            yield from _iter_node_paths(child, path + [key])


def _gate_nodes_for_height(tree: Dict[str, Any], *, root_key: str, height_train: int) -> List[str]:
    gate_nodes: List[str] = []
    for path, sub in _iter_node_paths(tree[root_key], [root_key]):
        if len(path) - 1 >= height_train:
            continue
        if isinstance(sub, (dict, list)) and len(sub) >= 2:
            gate_nodes.append("|".join(path))
    return list(dict.fromkeys(gate_nodes))


def _select_features(X: np.ndarray, y_bin: np.ndarray, gene_names: List[str], topk: int) -> List[str]:
    """Return the top-k genes ranked by ANOVA F-statistic."""
    from sklearn.feature_selection import f_classif

    scores, _ = f_classif(X, y_bin)
    scores = np.asarray(scores, dtype=float)
    scores = np.where(np.isfinite(scores), scores, -np.inf)
    idx = np.argsort(scores)[::-1][: int(topk)]
    return [gene_names[i] for i in idx]


def train_v4_improved(
    X_train: np.ndarray,
    y_sub_train: np.ndarray,
    hierarchy_tree: Dict[str, Any],
    *,
    root_key: str = "node",
    gene_names: List[str],
    topk: int,
    height_train: int,
    seed: int = 0,
    excluded_leaves: Optional[List[str]] = None,
    out_dir: Optional[str | Path] = None,
    model_hyperparams: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train the child classifiers of every internal node and save them under out_dir/child_models."""
    excluded = list(EXCLUDED_LEAVES if excluded_leaves is None else excluded_leaves)
    X = np.asarray(X_train, dtype=float)
    y = np.asarray(y_sub_train).astype(str)

    keep_mask = ~np.isin(y, np.asarray(excluded, dtype=object))
    X = X[keep_mask]
    y = y[keep_mask]

    kept_leaves = [leaf for leaf in walk_paths(hierarchy_tree) if leaf not in excluded]
    tree = _prune_tree_to_leaves(hierarchy_tree, kept_leaves, root_key=root_key)
    subtype_to_path = walk_paths(tree)
    node_to_leaves = node_to_leaves_from_subtype_paths(subtype_to_path)
    height_train = min(height_train, len(height_partitions(tree, root_key=root_key)))
    gate_nodes = _gate_nodes_for_height(tree, root_key=root_key, height_train=height_train)
    out_path = Path(out_dir) if out_dir is not None else None

    gates: Dict[str, Any] = {}
    for path, sub in _iter_node_paths(tree[root_key], [root_key]):
        node_path = "|".join(path)
        if node_path not in gate_nodes:
            continue
        if isinstance(sub, dict):
            children = [(f"{node_path}|{key}", node_to_leaves.get(f"{node_path}|{key}", [])) for key in sub]
        else:
            children = [(leaf, [leaf]) for leaf in sub]

        mask = np.isin(y, np.asarray(node_to_leaves.get(node_path, []), dtype=object))
        X_node = X[mask]
        y_node = y[mask]

        model_dir = None
        if out_path is not None:
            model_dir = out_path / "child_models" / _safe_id(node_path)
            model_dir.mkdir(parents=True, exist_ok=True)

        child_models: Dict[str, Any] = {}
        for child_name, leaves in children:
            y_bin = np.isin(y_node, np.asarray(leaves, dtype=object)).astype(int)
            selected = _select_features(X_node, y_bin, gene_names, topk)
            gene_idx = [gene_names.index(g) for g in selected]
            model = train_child_model(X_node, y_bin, gene_idx, seed=seed, hyperparams=model_hyperparams)
            child_models[child_name] = model
            if model_dir is not None:
                save_child_model(model, model_dir / f"{_safe_id(child_name)}.safe.pt")

        gates[node_path] = {"children": [name for name, _ in children], "child_models": child_models}

    return {
        "tree": tree,
        "root_key": root_key,
        "gates": gates,
        "gate_nodes": gate_nodes,
        "leaves": sorted(subtype_to_path),
    }
