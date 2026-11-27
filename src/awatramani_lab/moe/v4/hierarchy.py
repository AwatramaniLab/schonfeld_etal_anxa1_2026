"""Path and partition helpers for the HMoE hierarchy."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List


def walk_paths(tree: Dict[str, Any], path_prefix: List[str] | None = None) -> Dict[str, List[str]]:
    """Return a map of leaf subtype -> path list."""

    if path_prefix is None:
        path_prefix = []
    subtype_to_path: Dict[str, List[str]] = {}
    if isinstance(tree, list):
        for st in tree:
            subtype_to_path[st] = list(path_prefix)
        return subtype_to_path
    if isinstance(tree, dict):
        for node_label, child in tree.items():
            subtype_to_path.update(walk_paths(child, path_prefix + [node_label]))
        return subtype_to_path
    raise TypeError(f"Unexpected node type: {type(tree)} at path={path_prefix}")


def get_node(tree: Dict[str, Any], path_list: List[str]) -> Any:
    """Return the subtree found at the given path list."""

    cur: Any = tree
    for key in path_list:
        if not isinstance(cur, dict) or key not in cur:
            raise KeyError(f"Path not found: {path_list}")
        cur = cur[key]
    return cur


def height_partitions(
    tree: Dict[str, Any], root_key: str = "node", max_heights: int = 50
) -> Iterable[List[str]]:
    """Compute dendrogram-cut partitions by iterative expansion."""

    root_path = [root_key]
    current = [root_path]
    partitions: List[List[str]] = []

    for _h in range(max_heights):
        partitions.append(["|".join(p) for p in current])

        next_nodes: List[List[str]] = []
        any_expanded = False
        for p in current:
            sub = get_node(tree, p)
            if isinstance(sub, dict):
                any_expanded = True
                for child_key in sub.keys():
                    next_nodes.append(p + [child_key])
            elif isinstance(sub, list):
                next_nodes.append(p)
            else:
                raise TypeError(f"Unexpected node type at {p}: {type(sub)}")

        current = next_nodes
        if not any_expanded:
            break

    partitions = [list(dict.fromkeys(part)) for part in partitions]
    return partitions


def node_to_leaves_from_subtype_paths(subtype_to_path: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Return node_path -> list of leaf subtypes for all prefix nodes."""

    node_to_leaves: Dict[str, set] = {}
    for st, path in subtype_to_path.items():
        for d in range(len(path)):
            node = "|".join(path[: d + 1])
            node_to_leaves.setdefault(node, set()).add(st)
    return {k: sorted(list(v)) for k, v in node_to_leaves.items()}


def short_node_label_with_terminal(node_path: str, node_to_leaves: Dict[str, List[str]]) -> str:
    """Shorten a node path and optionally append the terminal leaf."""

    parts = node_path.split("|")
    last = parts[-1]

    fam = None
    for p in parts:
        if p.startswith("Calb1"):
            fam = "Calb1"
        elif p.startswith("Sox6"):
            fam = "Sox6"
        elif p.startswith("Gad2"):
            fam = "Gad2"
        elif p == "Lef1":
            fam = "Lef1"

    base = last if fam is None else (last if last.startswith(fam) else f"{fam} {last}")

    leaves = node_to_leaves.get(node_path, [])
    if len(leaves) == 1:
        return f"{base} ({leaves[0]})"
    return base
