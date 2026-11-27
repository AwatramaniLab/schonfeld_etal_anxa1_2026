"""Contracts for the integrated human scDRS checkpoint."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


TRAITS = (
    "pd", "scz", "adhd", "nicotine_dep", "bipolar",
    "chronic_pain", "mdd", "oud", "ocd", "anxiety_any",
    "fibromyalgia",
)
STUDY_CELL_COUNTS = {"Kamath": 22_048, "Siletti": 823}


def score_columns() -> list[str]:
    return [
        f"scdrs_{trait}_{kind}"
        for trait in TRAITS
        for kind in ("norm_score", "zscore")
    ]


def validate_integrated_score_table(
    scores: pd.DataFrame,
    observations: pd.DataFrame,
) -> None:
    """Require one complete score vector per trait across both human studies."""

    required = {"study", *score_columns()}
    if missing := sorted(required - set(scores.columns)):
        raise ValueError(f"integrated human scDRS scores lack columns: {missing}")
    if not scores.index.is_unique:
        raise ValueError("integrated human scDRS cell identifiers are not unique")
    if not observations.index.is_unique or "study" not in observations:
        raise ValueError("integrated human observations lack unique IDs or study")
    if not scores.index.equals(observations.index):
        raise ValueError("integrated human scDRS cell order or identity differs from H5AD")
    expected_study = observations["study"].astype(str)
    observed_study = scores["study"].astype(str)
    if not observed_study.equals(expected_study):
        raise ValueError("integrated human scDRS study identities differ from H5AD")
    if "disease_status" in observations:
        if "condition" not in scores:
            raise ValueError("integrated human scDRS scores lack condition identities")
        if not scores["condition"].astype(str).equals(
            observations["disease_status"].astype(str)
        ):
            raise ValueError("integrated human scDRS condition identities differ from H5AD")
    counts = observed_study.value_counts().to_dict()
    if counts != STUDY_CELL_COUNTS:
        raise ValueError(
            f"integrated human scDRS study counts are {counts}, expected {STUDY_CELL_COUNTS}"
        )
    values = scores[score_columns()].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("integrated human scDRS scores contain non-finite values")


def validate_score_manifest(manifest_path: Path, score_path: Path) -> dict:
    manifest = json.loads(Path(manifest_path).read_text())
    validation = manifest.get("validation", {})
    if validation.get("raw_count_scoring_complete") is not True:
        raise ValueError("human scDRS raw-count scoring checkpoint is incomplete")
    if validation.get("integrated_human_analysis_count") != len(TRAITS):
        raise ValueError(
            f"human scDRS checkpoint does not contain exactly {len(TRAITS)} analyses"
        )
    required = {
        "complete_score_vector_count": len(TRAITS),
        "source_score_column_count": len(score_columns()),
        "cell_ids_and_order_exact": True,
        "csv_values_equal_embedded_float32_values": True,
        "all_scores_finite": True,
        "raw_integer_count_source_verified": True,
        "condition_split_scoring_used": False,
    }
    if any(validation.get(key) != value for key, value in required.items()):
        raise ValueError("human scDRS score artifact validation is incomplete")
    if manifest.get("parameters", {}).get("analysis_design") != (
        "one integrated Kamath-plus-Siletti human result per trait"
    ):
        raise ValueError("human scDRS checkpoint has the wrong analysis design")
    output = manifest.get("output", {})
    if Path(str(output.get("path", ""))).expanduser().resolve() != Path(score_path).resolve():
        raise ValueError("human scDRS checkpoint points to a different score table")
    digest = hashlib.sha256()
    with Path(score_path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if output.get("sha256") != digest.hexdigest():
        raise ValueError("human scDRS checkpoint score-table hash is stale")
    inputs = manifest.get("inputs", {})
    if not inputs:
        raise ValueError("human scDRS checkpoint has no hashed source inputs")
    for path_text, record in inputs.items():
        path = Path(path_text).expanduser()
        if not path.is_file():
            raise ValueError(f"human scDRS checkpoint source is missing: {path}")
        if path.stat().st_size != int(record.get("size_bytes", -1)):
            raise ValueError(f"human scDRS checkpoint source size is stale: {path}")
        source_digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                source_digest.update(block)
        if record.get("sha256") != source_digest.hexdigest():
            raise ValueError(f"human scDRS checkpoint source hash is stale: {path}")
    return manifest
