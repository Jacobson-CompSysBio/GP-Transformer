#!/usr/bin/env python
"""Fit deterministic, canonical-input kernel GxE baselines.

The historical ``train_classical_gxe.py`` path is deliberately left alone: it
is a PCA ridge proxy.  For legacy flat inputs this script uses the frozen
2,224-marker/702-environment schema.  For normalized canonical bundles it
consumes the manifest-declared, versioned marker and environment panels.  It
implements three bounded cells:

``linear_main``
    The exact normalized linear feature map for ``K_G + K_E``.
``linear_rn``
    Linear main effects plus a deterministic TensorSketch approximation to
    ``K_G * K_E``.  No marker or environment PCs are used.
``gaussian_rn``
    Train-only median-bandwidth Gaussian random Fourier maps for G and E plus
    a TensorSketch approximation to their product kernel.

Repeated physical observations of a Hybrid x Env cell are collapsed to their
mean.  They can retain replicate-count weights (algebraically equivalent to
fitting every replicate, up to an additive constant) or receive equal-cell
weights for the label-unit ablation.  Predictions are expanded back to exact
physical ``row_index`` values for metrics and downstream OOF work.

This fitting process never opens ``y_test.csv``.  It freezes an unscored test
prediction artifact; ``score_kernel_predictions.py`` is the separate,
read-only 2024 scoring step.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.canonical_data import (
    CanonicalDataBundle,
    CanonicalVariant,
    fit_environment_transform,
    fit_hybrid_covariate_transform,
    fit_order_independent_genotypes,
)
from utils.data_integrity import extract_hybrid_series, split_hybrid_parents


DATA_DIR = Path("data/maize_data_2014-2023_vs_2024_v2")
OUT_ROOT = Path("data/results/kernel_baselines")
MARKER_RE = re.compile(r"^S\d+_\d+$")
EXPECTED_MARKERS = 2_224
EXPECTED_RAW_ENV = 705
ENV_CATEGORICAL_COLS = ("Irrigated", "Treatment", "Previous_Crop")
CELLS = ("linear_main", "linear_rn", "gaussian_rn")
PAIR_WEIGHTINGS = ("replicate", "equal")


def env_year(env: str) -> int:
    match = re.search(r"(\d{4})$", str(env).strip())
    if not match:
        raise ValueError(f"Could not parse a four-digit year from Env={env!r}")
    return int(match.group(1))


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _git_provenance(repo_root: Path) -> dict[str, Any]:
    def run(*arguments: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *arguments],
                cwd=repo_root,
                check=True,
                capture_output=True,
                text=True,
            )
            return result.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "status_sha256": (
            hashlib.sha256(status.encode("utf-8")).hexdigest()
            if status is not None
            else None
        ),
    }


def _first_positions(codes: np.ndarray, n_levels: int) -> np.ndarray:
    first = np.full(n_levels, codes.size, dtype=np.int64)
    np.minimum.at(first, codes, np.arange(codes.size, dtype=np.int64))
    if np.any(first == codes.size):
        raise AssertionError("Factorized entity level has no source row")
    return first


def _assert_constant_by_entity(
    values: np.ndarray,
    codes: np.ndarray,
    unique_values: np.ndarray,
    label: str,
    chunk_rows: int = 2_048,
) -> None:
    """Fail closed if a Hybrid/Env maps to inconsistent canonical features."""
    for start in range(0, values.shape[0], chunk_rows):
        stop = min(values.shape[0], start + chunk_rows)
        observed = values[start:stop]
        expected = unique_values[codes[start:stop]]
        equal = (observed == expected) | (np.isnan(observed) & np.isnan(expected))
        if not bool(np.all(equal)):
            bad_local = np.argwhere(~equal)[0]
            row = start + int(bad_local[0])
            col = int(bad_local[1])
            raise ValueError(
                f"Inconsistent {label} features within entity at row={row}, "
                f"feature_offset={col}. Canonical entity lookups must be constant."
            )


@dataclass
class CanonicalData:
    source_split: str
    meta: pd.DataFrame
    marker_columns: list[str]
    env_columns: list[str]
    g_values: np.ndarray
    e_values: np.ndarray
    g_codes: np.ndarray
    e_codes: np.ndarray
    g_keys: np.ndarray
    e_keys: np.ndarray
    hybrid_columns: list[str] = field(default_factory=list)
    h_values: np.ndarray | None = None
    y: np.ndarray | None = None

    @property
    def n_rows(self) -> int:
        return len(self.meta)


def load_canonical_x(data_dir: Path, split: str) -> CanonicalData:
    path = data_dir / f"X_{split}.csv"
    header = pd.read_csv(path, nrows=0).columns.tolist()
    header = [c for c in header if not str(c).startswith("Unnamed")]
    if "id" not in header or "Env" not in header:
        raise ValueError(f"{path} must contain id and Env")

    feature_columns = [c for c in header if c not in {"id", "Env"}]
    marker_columns = [c for c in feature_columns if MARKER_RE.fullmatch(str(c))]
    if len(marker_columns) != EXPECTED_MARKERS:
        raise ValueError(
            f"{path} has {len(marker_columns)} marker columns matching S<chr>_<pos>; "
            f"expected exactly {EXPECTED_MARKERS}"
        )
    raw_env_columns = [c for c in feature_columns if c not in set(marker_columns)]
    if len(raw_env_columns) != EXPECTED_RAW_ENV:
        raise ValueError(
            f"{path} has {len(raw_env_columns)} non-marker environment columns; "
            f"expected exactly {EXPECTED_RAW_ENV}"
        )
    missing_categorical = [c for c in ENV_CATEGORICAL_COLS if c not in raw_env_columns]
    if missing_categorical:
        raise ValueError(f"{path} is missing categorical env columns: {missing_categorical}")
    env_columns = [c for c in raw_env_columns if c not in ENV_CATEGORICAL_COLS]
    if len(env_columns) != EXPECTED_RAW_ENV - len(ENV_CATEGORICAL_COLS):
        raise AssertionError("Unexpected canonical numeric environment feature count")

    usecols = ["id", "Env", *marker_columns, *env_columns]
    dtypes: dict[str, Any] = {"id": str, "Env": str}
    dtypes.update({c: np.float32 for c in marker_columns})
    dtypes.update({c: np.float32 for c in env_columns})
    frame = pd.read_csv(path, usecols=usecols, dtype=dtypes)

    meta = frame[["id", "Env"]].copy()
    meta["Hybrid"] = extract_hybrid_series(
        meta["id"], meta["Env"], source=f"kernel {split} rows"
    )
    meta["parent1"], meta["parent2"] = split_hybrid_parents(meta["Hybrid"])
    meta["Year"] = meta["Env"].map(env_year).astype(np.int16)
    meta["row_index"] = np.arange(len(meta), dtype=np.int64)
    meta["source_split"] = split

    g_all = frame[marker_columns].to_numpy(dtype=np.float32, copy=True)
    e_all = frame[env_columns].to_numpy(dtype=np.float32, copy=True)
    g_codes, g_keys = pd.factorize(meta["Hybrid"], sort=True)
    e_codes, e_keys = pd.factorize(meta["Env"], sort=True)
    if np.any(g_codes < 0) or np.any(e_codes < 0):
        raise ValueError(f"{path} contains missing Hybrid or Env entity keys")
    g_first = _first_positions(g_codes, len(g_keys))
    e_first = _first_positions(e_codes, len(e_keys))
    g_values = np.ascontiguousarray(g_all[g_first], dtype=np.float32)
    e_values = np.ascontiguousarray(e_all[e_first], dtype=np.float32)
    _assert_constant_by_entity(g_all, g_codes, g_values, "marker/Hybrid")
    _assert_constant_by_entity(e_all, e_codes, e_values, "environment/Env")
    del frame, g_all, e_all
    gc.collect()

    return CanonicalData(
        source_split=split,
        meta=meta,
        marker_columns=marker_columns,
        env_columns=env_columns,
        g_values=g_values,
        e_values=e_values,
        g_codes=np.asarray(g_codes, dtype=np.int32),
        e_codes=np.asarray(e_codes, dtype=np.int32),
        g_keys=np.asarray(g_keys, dtype=str),
        e_keys=np.asarray(e_keys, dtype=str),
    )


def load_train_data(data_dir: Path) -> CanonicalData:
    data = load_canonical_x(data_dir, "train")
    y_path = data_dir / "y_train.csv"
    y_frame = pd.read_csv(y_path, usecols=["id", "Yield_Mg_ha"], dtype={"id": str})
    y = y_frame["Yield_Mg_ha"].to_numpy(dtype=np.float64)
    if len(y) != data.n_rows:
        raise ValueError(f"X_train/y_train row mismatch: {data.n_rows} != {len(y)}")
    x_ids = data.meta["id"].astype(str).to_numpy()
    y_ids = y_frame["id"].astype(str).to_numpy()
    if not np.array_equal(x_ids, y_ids):
        mismatch = int(np.flatnonzero(x_ids != y_ids)[0])
        raise ValueError(f"X_train/y_train id mismatch at physical row_index={mismatch}")
    if not bool(np.all(np.isfinite(y))):
        raise ValueError("y_train contains non-finite values")
    data.y = y
    return data


def canonical_data_from_variant(
    view: CanonicalVariant,
    *,
    genotype_values: pd.DataFrame | None = None,
    environment_values: pd.DataFrame | None = None,
    hybrid_covariate_values: pd.DataFrame | None = None,
) -> CanonicalData:
    """Materialize normalized entity tables without expanding them by plot row."""

    rows = view.rows
    meta_columns = ["id", "Env", "Hybrid", "row_index"]
    if "source_row_index" in rows:
        meta_columns.append("source_row_index")
    meta = rows.loc[:, meta_columns].copy()
    meta["parent1"], meta["parent2"] = split_hybrid_parents(
        meta["Hybrid"], strict=True
    )
    meta["Year"] = meta["Env"].map(env_year).astype(np.int16)
    meta["source_split"] = view.split

    marker_columns = list(view.marker_columns)
    env_columns = list(view.environment_columns)
    hybrid_columns = list(view.hybrid_columns)
    g_frame = view.genotypes if genotype_values is None else genotype_values
    e_frame = view.environments if environment_values is None else environment_values
    if "Hybrid" not in g_frame or "Env" not in e_frame:
        raise ValueError("Normalized entity values must contain Hybrid/Env keys")
    h_frame: pd.DataFrame | None = None
    if hybrid_columns:
        h_frame = (
            view.hybrid_covariates
            if hybrid_covariate_values is None
            else hybrid_covariate_values
        )
        if h_frame is None or "Hybrid" not in h_frame:
            raise ValueError(
                "Normalized hybrid covariate values must contain a Hybrid key"
            )
    elif hybrid_covariate_values is not None:
        raise ValueError(
            "hybrid_covariate_values was supplied for a variant without hybrid covariates"
        )

    g_codes, g_keys = pd.factorize(meta["Hybrid"], sort=True)
    e_codes, e_keys = pd.factorize(meta["Env"], sort=True)
    if np.any(g_codes < 0) or np.any(e_codes < 0):
        raise ValueError(f"Normalized {view.name}/{view.split} rows contain missing entities")
    try:
        g_values = (
            g_frame.set_index("Hybrid", verify_integrity=True)
            .loc[g_keys, marker_columns]
            .to_numpy(dtype=np.float32, copy=True)
        )
        e_values = (
            e_frame.set_index("Env", verify_integrity=True)
            .loc[e_keys, env_columns]
            .to_numpy(dtype=np.float32, copy=True)
        )
        h_values = (
            h_frame.set_index("Hybrid", verify_integrity=True)
            .loc[g_keys, hybrid_columns]
            .to_numpy(dtype=np.float32, copy=True)
            if h_frame is not None
            else None
        )
    except KeyError as exc:
        raise ValueError(
            f"Normalized {view.name}/{view.split} transform is missing a declared "
            f"entity or feature: {exc}"
        ) from exc

    y: np.ndarray | None = None
    if view.split == "train":
        if "Yield_Mg_ha" not in rows:
            raise ValueError("Normalized training rows are missing Yield_Mg_ha")
        y = rows["Yield_Mg_ha"].to_numpy(dtype=np.float64, copy=True)
        if not bool(np.isfinite(y).all()):
            raise ValueError("Normalized training targets contain non-finite values")
    elif "Yield_Mg_ha" in rows:
        # Test labels are forbidden in fitting inputs.  The bundle builder emits
        # them in a separate scorer-only file, so their presence here is a
        # fail-closed schema error rather than an invitation to silently ignore.
        raise ValueError(
            f"Normalized test rows for {view.name!r} contain Yield_Mg_ha; "
            "test targets must be isolated from the fitting bundle"
        )

    return CanonicalData(
        source_split=view.split,
        meta=meta,
        marker_columns=marker_columns,
        env_columns=env_columns,
        g_values=np.ascontiguousarray(g_values, dtype=np.float32),
        e_values=np.ascontiguousarray(e_values, dtype=np.float32),
        g_codes=np.asarray(g_codes, dtype=np.int32),
        e_codes=np.asarray(e_codes, dtype=np.int32),
        g_keys=np.asarray(g_keys, dtype=str),
        e_keys=np.asarray(e_keys, dtype=str),
        hybrid_columns=hybrid_columns,
        h_values=(
            np.ascontiguousarray(h_values, dtype=np.float32)
            if h_values is not None
            else None
        ),
        y=y,
    )


@dataclass
class NormalizedStage:
    train: CanonicalData
    test: CanonicalData | None
    genotype_provenance: dict[str, Any]
    environment_provenance: dict[str, Any]
    hybrid_provenance: dict[str, Any] | None


def fit_normalized_stage(
    train_view: CanonicalVariant,
    reference_mask: np.ndarray,
    *,
    test_view: CanonicalVariant | None = None,
) -> NormalizedStage:
    """Fit and apply one leakage-safe entity transform stage.

    The inner stage uses only inner-training hybrids and unique environments;
    the refit stage uses all historical training hybrids and unique
    environments.  Both transforms are applied to every entity from the frozen
    bundle, including validation/test entities, without using their values as
    fit donors.
    """

    reference_mask = np.asarray(reference_mask, dtype=bool)
    if reference_mask.shape != (len(train_view.rows),) or not reference_mask.any():
        raise ValueError("Normalized transform reference_mask has invalid shape or is empty")
    reference_rows = train_view.rows.loc[reference_mask]
    reference_hybrids = sorted(reference_rows["Hybrid"].astype(str).unique())
    reference_envs = sorted(reference_rows["Env"].astype(str).unique())
    genotype = fit_order_independent_genotypes(train_view, reference_hybrids)
    environment = fit_environment_transform(train_view, reference_envs)
    hybrid = (
        fit_hybrid_covariate_transform(train_view, reference_hybrids)
        if train_view.hybrid_columns
        else None
    )
    train = canonical_data_from_variant(
        train_view,
        genotype_values=genotype.values,
        environment_values=environment.values,
        hybrid_covariate_values=(hybrid.values if hybrid is not None else None),
    )
    test = None
    if test_view is not None:
        if (
            train_view.marker_columns != test_view.marker_columns
            or train_view.environment_columns != test_view.environment_columns
            or train_view.hybrid_feature_set != test_view.hybrid_feature_set
            or train_view.hybrid_columns != test_view.hybrid_columns
        ):
            raise ValueError("Normalized train/test manifest feature panels differ")
        test = canonical_data_from_variant(
            test_view,
            genotype_values=genotype.values,
            environment_values=environment.values,
            hybrid_covariate_values=(
                hybrid.values if hybrid is not None else None
            ),
        )
    return NormalizedStage(
        train=train,
        test=test,
        genotype_provenance=genotype.provenance,
        environment_provenance=environment.provenance,
        hybrid_provenance=(hybrid.provenance if hybrid is not None else None),
    )


@dataclass
class PairTable:
    positions: np.ndarray
    row_to_pair: np.ndarray
    pair_g_codes: np.ndarray
    pair_e_codes: np.ndarray
    counts: np.ndarray
    y_mean: np.ndarray | None


def aggregate_pairs(data: CanonicalData, row_mask: np.ndarray) -> PairTable:
    positions = np.flatnonzero(np.asarray(row_mask, dtype=bool))
    if positions.size == 0:
        raise ValueError("Cannot aggregate an empty row selection")
    pair_index = pd.MultiIndex.from_arrays(
        [
            data.meta["Hybrid"].to_numpy()[positions],
            data.meta["Env"].to_numpy()[positions],
        ],
        names=["Hybrid", "Env"],
    )
    row_to_pair, pair_keys = pd.factorize(pair_index, sort=True)
    if np.any(row_to_pair < 0):
        raise ValueError("Missing Hybrid x Env pair key")
    n_pairs = len(pair_keys)
    first_local = _first_positions(row_to_pair, n_pairs)
    first_global = positions[first_local]
    counts = np.bincount(row_to_pair, minlength=n_pairs).astype(np.float64)
    y_mean = None
    if data.y is not None:
        sums = np.bincount(
            row_to_pair,
            weights=data.y[positions],
            minlength=n_pairs,
        )
        y_mean = sums / counts
    return PairTable(
        positions=positions,
        row_to_pair=np.asarray(row_to_pair, dtype=np.int32),
        pair_g_codes=data.g_codes[first_global],
        pair_e_codes=data.e_codes[first_global],
        counts=counts,
        y_mean=y_mean,
    )


def pair_sample_weights(pairs: PairTable, weighting: str) -> np.ndarray:
    if weighting == "replicate":
        return pairs.counts
    if weighting == "equal":
        return np.ones(len(pairs.counts), dtype=np.float64)
    raise ValueError(f"Unknown pair weighting {weighting!r}; expected {PAIR_WEIGHTINGS}")


class TrainOnlyStandardizer:
    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.all_missing_: int = 0
        self.constant_: int = 0

    def fit(self, x: np.ndarray) -> "TrainOnlyStandardizer":
        with np.errstate(invalid="ignore"):
            mean = np.nanmean(x.astype(np.float64), axis=0)
            scale = np.nanstd(x.astype(np.float64), axis=0, ddof=0)
        all_missing = ~np.isfinite(mean)
        constant = ~np.isfinite(scale) | (scale <= 1e-8)
        mean[all_missing] = 0.0
        scale[constant] = 1.0
        self.mean_ = mean.astype(np.float32)
        self.scale_ = scale.astype(np.float32)
        self.all_missing_ = int(all_missing.sum())
        self.constant_ = int(constant.sum())
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Standardizer has not been fit")
        out = (x.astype(np.float32, copy=False) - self.mean_) / self.scale_
        # Mean imputation in standardized space.
        np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return np.asarray(out, dtype=np.float32)


def median_pairwise_distance(
    x: np.ndarray,
    seed: int,
    max_pairs: int = 4_096,
) -> float:
    if len(x) < 2:
        return 1.0
    rng = np.random.default_rng(seed)
    n_pairs = min(int(max_pairs), max(1, len(x) * 4))
    left = rng.integers(0, len(x), size=n_pairs)
    right = rng.integers(0, len(x), size=n_pairs)
    equal = left == right
    while bool(equal.any()):
        right[equal] = rng.integers(0, len(x), size=int(equal.sum()))
        equal = left == right
    diff = x[left].astype(np.float64) - x[right].astype(np.float64)
    distance = np.sqrt(np.einsum("ij,ij->i", diff, diff))
    distance = distance[np.isfinite(distance) & (distance > 1e-12)]
    if not len(distance):
        return 1.0
    return float(np.median(distance))


def _mean_diag_scale(features: np.ndarray, fit_codes: np.ndarray) -> float:
    selected = features[np.asarray(fit_codes, dtype=np.int64)]
    diag = np.einsum("ij,ij->i", selected, selected, dtype=np.float64)
    mean_diag = float(np.mean(diag)) if len(diag) else 1.0
    return math.sqrt(max(mean_diag, 1e-12))


class TensorSketch:
    """Deterministic TensorSketch for a cross-product feature map."""

    def __init__(self, left_dim: int, right_dim: int, output_dim: int, seed: int):
        if output_dim <= 0:
            raise ValueError("TensorSketch output_dim must be positive")
        self.left_dim = int(left_dim)
        self.right_dim = int(right_dim)
        self.output_dim = int(output_dim)
        rng = np.random.default_rng(seed)
        left_hash = rng.integers(0, output_dim, size=left_dim, dtype=np.int32)
        right_hash = rng.integers(0, output_dim, size=right_dim, dtype=np.int32)
        left_sign = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=left_dim)
        right_sign = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=right_dim)
        self.left_projection = sparse.csr_matrix(
            (left_sign, (np.arange(left_dim), left_hash)),
            shape=(left_dim, output_dim),
            dtype=np.float32,
        )
        self.right_projection = sparse.csr_matrix(
            (right_sign, (np.arange(right_dim), right_hash)),
            shape=(right_dim, output_dim),
            dtype=np.float32,
        )

    def transform(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        if left.shape[0] != right.shape[0]:
            raise ValueError("TensorSketch inputs must have equal row counts")
        if left.shape[1] != self.left_dim or right.shape[1] != self.right_dim:
            raise ValueError("TensorSketch input dimension mismatch")
        left_sketch = np.asarray(left @ self.left_projection, dtype=np.float32)
        right_sketch = np.asarray(right @ self.right_projection, dtype=np.float32)
        product = np.fft.rfft(left_sketch, axis=1) * np.fft.rfft(right_sketch, axis=1)
        return np.fft.irfft(product, n=self.output_dim, axis=1).astype(np.float32)


class KernelFeatureBuilder:
    def __init__(
        self,
        cell: str,
        interaction_dim: int,
        rbf_g_dim: int,
        rbf_e_dim: int,
        seed: int,
        chunk_rows: int = 2_048,
    ) -> None:
        if cell not in CELLS:
            raise ValueError(f"Unknown cell {cell!r}; expected one of {CELLS}")
        self.cell = cell
        self.interaction_dim = int(interaction_dim)
        self.rbf_g_dim = int(rbf_g_dim)
        self.rbf_e_dim = int(rbf_e_dim)
        self.seed = int(seed)
        self.chunk_rows = int(chunk_rows)
        self.g_standardizer = TrainOnlyStandardizer()
        self.h_standardizer = TrainOnlyStandardizer()
        self.e_standardizer = TrainOnlyStandardizer()
        self.g_linear_scale = 1.0
        self.h_linear_scale = 1.0
        self.e_linear_scale = 1.0
        self.g_bandwidth: float | None = None
        self.e_bandwidth: float | None = None
        self.g_omega: np.ndarray | None = None
        self.g_phase: np.ndarray | None = None
        self.e_omega: np.ndarray | None = None
        self.e_phase: np.ndarray | None = None
        self.g_rff_scale = 1.0
        self.e_rff_scale = 1.0
        self.interaction_scale = 1.0
        self.tensor_sketch: TensorSketch | None = None
        self.fit_g_codes: np.ndarray | None = None
        self.fit_e_codes: np.ndarray | None = None
        self.g_input_dim: int | None = None
        self.h_input_dim: int = 0
        self.hybrid_columns: list[str] = []
        self.e_input_dim: int | None = None

    @property
    def has_interaction(self) -> bool:
        return self.cell in {"linear_rn", "gaussian_rn"}

    @property
    def has_hybrid_component(self) -> bool:
        return self.h_input_dim > 0

    def _rff(
        self,
        x: np.ndarray,
        omega: np.ndarray,
        phase: np.ndarray,
        scale: float,
    ) -> np.ndarray:
        result = np.empty((len(x), omega.shape[1]), dtype=np.float32)
        amplitude = math.sqrt(2.0 / omega.shape[1]) / float(scale)
        for start in range(0, len(x), self.chunk_rows):
            stop = min(len(x), start + self.chunk_rows)
            projected = x[start:stop] @ omega
            projected += phase
            result[start:stop] = np.cos(projected) * amplitude
        return result

    def fit(self, data: CanonicalData, fit_pairs: PairTable) -> "KernelFeatureBuilder":
        self.g_input_dim = int(data.g_values.shape[1])
        self.e_input_dim = int(data.e_values.shape[1])
        if (data.h_values is None) != (len(data.hybrid_columns) == 0):
            raise ValueError(
                "Canonical hybrid_columns/h_values must either both be present or absent"
            )
        self.h_input_dim = (
            int(data.h_values.shape[1]) if data.h_values is not None else 0
        )
        self.hybrid_columns = list(data.hybrid_columns)
        if self.h_input_dim != len(data.hybrid_columns):
            raise ValueError(
                "Canonical hybrid covariate matrix width does not match hybrid_columns"
            )
        if data.h_values is not None:
            if data.h_values.shape[0] != len(data.g_keys):
                raise ValueError(
                    "Canonical hybrid covariates must align one-to-one with g_keys"
                )
            if not np.isfinite(data.h_values).all():
                raise ValueError(
                    "Canonical hybrid covariates must be transformed to finite values"
                )
        fit_g_codes = np.unique(fit_pairs.pair_g_codes).astype(np.int64)
        fit_e_codes = np.unique(fit_pairs.pair_e_codes).astype(np.int64)
        self.fit_g_codes = fit_g_codes
        self.fit_e_codes = fit_e_codes
        self.g_standardizer.fit(data.g_values[fit_g_codes])
        self.e_standardizer.fit(data.e_values[fit_e_codes])
        g_scaled = self.g_standardizer.transform(data.g_values)
        e_scaled = self.e_standardizer.transform(data.e_values)
        h_scaled = None
        if data.h_values is not None:
            self.h_standardizer.fit(data.h_values[fit_g_codes])
            h_scaled = self.h_standardizer.transform(data.h_values)

        self.g_linear_scale = _mean_diag_scale(g_scaled, fit_g_codes)
        self.e_linear_scale = _mean_diag_scale(e_scaled, fit_e_codes)
        if h_scaled is not None:
            self.h_linear_scale = _mean_diag_scale(h_scaled, fit_g_codes)

        if self.cell == "gaussian_rn":
            self.g_bandwidth = median_pairwise_distance(
                g_scaled[fit_g_codes], self.seed + 101
            )
            self.e_bandwidth = median_pairwise_distance(
                e_scaled[fit_e_codes], self.seed + 211
            )
            rng_g = np.random.default_rng(self.seed + 307)
            rng_e = np.random.default_rng(self.seed + 401)
            self.g_omega = rng_g.normal(
                loc=0.0,
                scale=1.0 / self.g_bandwidth,
                size=(g_scaled.shape[1], self.rbf_g_dim),
            ).astype(np.float32)
            self.g_phase = rng_g.uniform(
                0.0, 2.0 * np.pi, size=self.rbf_g_dim
            ).astype(np.float32)
            self.e_omega = rng_e.normal(
                loc=0.0,
                scale=1.0 / self.e_bandwidth,
                size=(e_scaled.shape[1], self.rbf_e_dim),
            ).astype(np.float32)
            self.e_phase = rng_e.uniform(
                0.0, 2.0 * np.pi, size=self.rbf_e_dim
            ).astype(np.float32)
            raw_g = self._rff(g_scaled, self.g_omega, self.g_phase, scale=1.0)
            raw_e = self._rff(e_scaled, self.e_omega, self.e_phase, scale=1.0)
            self.g_rff_scale = _mean_diag_scale(raw_g, fit_g_codes)
            self.e_rff_scale = _mean_diag_scale(raw_e, fit_e_codes)
            g_map = raw_g / self.g_rff_scale
            e_map = raw_e / self.e_rff_scale
        else:
            g_map = g_scaled / self.g_linear_scale
            e_map = e_scaled / self.e_linear_scale

        if self.has_interaction:
            self.tensor_sketch = TensorSketch(
                g_map.shape[1],
                e_map.shape[1],
                self.interaction_dim,
                self.seed + 503,
            )
            rng = np.random.default_rng(self.seed + 601)
            n_sample = min(8_192, len(fit_pairs.pair_g_codes))
            sample = rng.choice(len(fit_pairs.pair_g_codes), size=n_sample, replace=False)
            sketch = self.tensor_sketch.transform(
                g_map[fit_pairs.pair_g_codes[sample]],
                e_map[fit_pairs.pair_e_codes[sample]],
            )
            diag = np.einsum("ij,ij->i", sketch, sketch, dtype=np.float64)
            self.interaction_scale = math.sqrt(max(float(np.mean(diag)), 1e-12))
        return self

    def entity_maps(self, data: CanonicalData) -> tuple[np.ndarray, np.ndarray]:
        g_scaled = self.g_standardizer.transform(data.g_values)
        e_scaled = self.e_standardizer.transform(data.e_values)
        if self.cell == "gaussian_rn":
            if any(
                value is None
                for value in (self.g_omega, self.g_phase, self.e_omega, self.e_phase)
            ):
                raise RuntimeError("Gaussian feature builder has not been fit")
            g_map = self._rff(
                g_scaled,
                self.g_omega,  # type: ignore[arg-type]
                self.g_phase,  # type: ignore[arg-type]
                self.g_rff_scale,
            )
            e_map = self._rff(
                e_scaled,
                self.e_omega,  # type: ignore[arg-type]
                self.e_phase,  # type: ignore[arg-type]
                self.e_rff_scale,
            )
        else:
            g_map = g_scaled / self.g_linear_scale
            e_map = e_scaled / self.e_linear_scale
        return np.asarray(g_map, dtype=np.float32), np.asarray(e_map, dtype=np.float32)

    def hybrid_map(self, data: CanonicalData) -> np.ndarray | None:
        """Return the separately normalized linear hybrid-covariate map."""

        if not self.has_hybrid_component:
            if data.h_values is not None or data.hybrid_columns:
                raise ValueError(
                    "Kernel builder without H cannot consume hybrid covariates"
                )
            return None
        if data.h_values is None:
            raise ValueError("Kernel builder requires hybrid covariate values")
        if list(data.hybrid_columns) != self.hybrid_columns:
            raise ValueError("Hybrid covariate columns differ from fitted builder")
        if data.h_values.shape[1] != self.h_input_dim:
            raise ValueError("Hybrid covariate dimension differs from fitted builder")
        if not np.isfinite(data.h_values).all():
            raise ValueError("Hybrid covariates must be finite after frozen transform")
        h_scaled = self.h_standardizer.transform(data.h_values)
        return np.asarray(h_scaled / self.h_linear_scale, dtype=np.float32)

    def assemble(self, data: CanonicalData, pairs: PairTable) -> np.ndarray:
        g_map, e_map = self.entity_maps(data)
        h_map = self.hybrid_map(data)
        g_dim = g_map.shape[1]
        h_dim = h_map.shape[1] if h_map is not None else 0
        e_dim = e_map.shape[1]
        total_dim = (
            g_dim
            + h_dim
            + e_dim
            + (self.interaction_dim if self.has_interaction else 0)
        )
        out = np.empty((len(pairs.pair_g_codes), total_dim), dtype=np.float32)
        component_count = 2 + int(self.has_hybrid_component) + int(self.has_interaction)
        component_factor = 1.0 / math.sqrt(component_count)
        for start in range(0, len(out), self.chunk_rows):
            stop = min(len(out), start + self.chunk_rows)
            left = g_map[pairs.pair_g_codes[start:stop]]
            right = e_map[pairs.pair_e_codes[start:stop]]
            out[start:stop, :g_dim] = left * component_factor
            h_end = g_dim
            if h_map is not None:
                h_end += h_dim
                out[start:stop, g_dim:h_end] = (
                    h_map[pairs.pair_g_codes[start:stop]] * component_factor
                )
            out[start:stop, h_end : h_end + e_dim] = right * component_factor
            if self.has_interaction:
                if self.tensor_sketch is None:
                    raise RuntimeError("Interaction feature builder has not been fit")
                interaction = self.tensor_sketch.transform(left, right)
                out[start:stop, h_end + e_dim :] = (
                    interaction * (component_factor / self.interaction_scale)
                )
        return out

    def manifest(self) -> dict[str, Any]:
        if self.g_input_dim is None or self.e_input_dim is None:
            raise RuntimeError("Kernel feature builder has not been fit")
        h_term = "+ K_H_linear " if self.has_hybrid_component else ""
        component_count = 2 + int(self.has_hybrid_component) + int(self.has_interaction)
        if self.cell == "linear_main":
            formula = (
                f"(K_G_linear {h_term}+ K_E_linear) / {component_count}"
            )
            approximation = "exact normalized linear main-effect feature map"
        elif self.cell == "linear_rn":
            formula = (
                f"(K_G_linear {h_term}+ K_E_linear + "
                f"K_G_linear*K_E_linear) / {component_count}"
            )
            approximation = "exact main maps; deterministic TensorSketch interaction"
        else:
            formula = (
                f"(K_G_rbf {h_term}+ K_E_rbf + "
                f"K_G_rbf*K_E_rbf) / {component_count}"
            )
            approximation = "deterministic random Fourier maps plus TensorSketch interaction"
        return {
            "cell": self.cell,
            "kernel_formula": formula,
            "approximation": approximation,
            "marker_pca": False,
            "g_feature_dim": (
                self.rbf_g_dim if self.cell == "gaussian_rn" else self.g_input_dim
            ),
            "h_feature_dim": self.h_input_dim,
            "e_feature_dim": (
                self.rbf_e_dim
                if self.cell == "gaussian_rn"
                else self.e_input_dim
            ),
            "g_input_dim": self.g_input_dim,
            "h_input_dim": self.h_input_dim,
            "hybrid_columns": self.hybrid_columns,
            "e_input_dim": self.e_input_dim,
            "hybrid_component": (
                "separate_normalized_linear_main_effect"
                if self.has_hybrid_component
                else None
            ),
            "hybrid_interaction": False,
            "interaction_dim": self.interaction_dim if self.has_interaction else 0,
            "g_bandwidth": self.g_bandwidth,
            "e_bandwidth": self.e_bandwidth,
            "g_linear_scale": self.g_linear_scale,
            "h_linear_scale": (
                self.h_linear_scale if self.has_hybrid_component else None
            ),
            "e_linear_scale": self.e_linear_scale,
            "g_rff_scale": self.g_rff_scale,
            "e_rff_scale": self.e_rff_scale,
            "interaction_scale": self.interaction_scale,
            "all_missing_marker_columns": self.g_standardizer.all_missing_,
            "all_missing_hybrid_columns": (
                self.h_standardizer.all_missing_
                if self.has_hybrid_component
                else 0
            ),
            "all_missing_env_columns": self.e_standardizer.all_missing_,
            "constant_marker_columns": self.g_standardizer.constant_,
            "constant_hybrid_columns": (
                self.h_standardizer.constant_
                if self.has_hybrid_component
                else 0
            ),
            "constant_env_columns": self.e_standardizer.constant_,
            "seed": self.seed,
        }


def safe_pcc(actual: np.ndarray, pred: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    valid = np.isfinite(actual) & np.isfinite(pred)
    actual = actual[valid]
    pred = pred[valid]
    if (
        len(actual) < 2
        or np.allclose(actual, actual[0])
        or np.allclose(pred, pred[0])
    ):
        return float("nan")
    return float(np.corrcoef(actual, pred)[0, 1])


def metrics(frame: pd.DataFrame) -> dict[str, Any]:
    env_pcc: list[float] = []
    env_mse: list[float] = []
    weighted_num = 0.0
    weighted_den = 0
    for _, group in frame.groupby("Env", sort=False):
        correlation = safe_pcc(group["Actual"].to_numpy(), group["Pred"].to_numpy())
        if np.isfinite(correlation):
            env_pcc.append(correlation)
            weighted_num += correlation * len(group)
            weighted_den += len(group)
        residual = group["Actual"].to_numpy() - group["Pred"].to_numpy()
        env_mse.append(float(np.mean(residual**2)))
    residual = frame["Actual"].to_numpy() - frame["Pred"].to_numpy()
    return {
        "n_rows": int(len(frame)),
        "n_envs": int(frame["Env"].nunique()),
        "global_pcc": safe_pcc(frame["Actual"].to_numpy(), frame["Pred"].to_numpy()),
        "global_mse": float(np.mean(residual**2)),
        "env_avg_pearson": float(np.mean(env_pcc)) if env_pcc else float("nan"),
        "env_weighted_pearson": (
            float(weighted_num / weighted_den) if weighted_den else float("nan")
        ),
        "env_mse": float(np.mean(env_mse)) if env_mse else float("nan"),
    }


def prediction_frame(
    data: CanonicalData,
    pairs: PairTable,
    pair_pred: np.ndarray,
    model_name: str,
    checkpoint_dir: str,
    include_actual: bool,
) -> pd.DataFrame:
    positions = pairs.positions
    pred = np.asarray(pair_pred, dtype=np.float64)[pairs.row_to_pair]
    columns: dict[str, Any] = {
        "source_split": data.source_split,
        "row_index": data.meta["row_index"].to_numpy()[positions],
        "id": data.meta["id"].to_numpy()[positions],
        "Env": data.meta["Env"].to_numpy()[positions],
        "Hybrid": data.meta["Hybrid"].to_numpy()[positions],
        "parent1": data.meta["parent1"].to_numpy()[positions],
        "parent2": data.meta["parent2"].to_numpy()[positions],
    }
    if "source_row_index" in data.meta:
        columns["source_row_index"] = data.meta["source_row_index"].to_numpy()[positions]
    if include_actual:
        if data.y is None:
            raise ValueError("Actual labels requested for an unlabeled split")
        columns["Actual"] = data.y[positions]
    columns.update(
        {
            "Pred": pred,
            "RankPred": pred,
            "model_name": model_name,
            "checkpoint_dir": checkpoint_dir,
        }
    )
    return pd.DataFrame(columns)


def fit_ridge(
    x: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    alpha: float,
    tol: float,
    max_iter: int,
) -> tuple[Ridge, float, float]:
    weight = np.asarray(sample_weight, dtype=np.float64)
    target_mean = float(np.average(y, weights=weight))
    variance = float(np.average((y - target_mean) ** 2, weights=weight))
    target_std = math.sqrt(max(variance, 1e-12))
    target = ((y - target_mean) / target_std).astype(np.float32)
    model = Ridge(
        alpha=float(alpha),
        fit_intercept=True,
        solver="lsqr",
        tol=float(tol),
        max_iter=int(max_iter),
        copy_X=True,
    )
    model.fit(x, target, sample_weight=weight)
    return model, target_mean, target_std


def predict_ridge(model: Ridge, x: np.ndarray, mean: float, std: float) -> np.ndarray:
    return model.predict(x).astype(np.float64) * std + mean


def compute_split_masks(
    train: CanonicalData,
    val_scheme: str,
    val_year: int,
    train_year_max: int,
    leo_val_fraction: float,
    split_seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    years = train.meta["Year"].to_numpy()
    if val_scheme == "year":
        fit_mask = years <= int(train_year_max)
        val_mask = years == int(val_year)
        details: dict[str, Any] = {
            "val_scheme": "year",
            "train_year_max": int(train_year_max),
            "val_year": int(val_year),
        }
    elif val_scheme == "leo":
        pretest = years < 2024
        envs = np.sort(train.meta.loc[pretest, "Env"].astype(str).unique())
        n_val = max(1, int(len(envs) * float(leo_val_fraction)))
        rng = np.random.default_rng(split_seed)
        val_envs = np.sort(rng.choice(envs, size=n_val, replace=False))
        val_mask = pretest & train.meta["Env"].isin(val_envs).to_numpy()
        fit_mask = pretest & ~val_mask
        details = {
            "val_scheme": "leo",
            "leo_val_fraction": float(leo_val_fraction),
            "split_seed": int(split_seed),
            "val_envs": val_envs.tolist(),
        }
    else:
        raise ValueError("val_scheme must be year or leo")
    if not bool(fit_mask.any()) or not bool(val_mask.any()):
        raise ValueError(
            f"Empty inner split: fit_rows={int(fit_mask.sum())}, "
            f"val_rows={int(val_mask.sum())}"
        )
    if bool(np.any(fit_mask & val_mask)):
        raise AssertionError("Inner fit and validation masks overlap")
    return fit_mask, val_mask, details


def _save_model_npz(
    path: Path,
    model: Ridge,
    target_mean: float,
    target_std: float,
    builder: KernelFeatureBuilder,
) -> None:
    arrays: dict[str, Any] = {
        "coef": np.asarray(model.coef_, dtype=np.float32),
        "intercept": np.asarray(model.intercept_, dtype=np.float64),
        "target_mean": np.asarray(target_mean, dtype=np.float64),
        "target_std": np.asarray(target_std, dtype=np.float64),
        "g_mean": builder.g_standardizer.mean_,
        "g_scale": builder.g_standardizer.scale_,
        "e_mean": builder.e_standardizer.mean_,
        "e_scale": builder.e_standardizer.scale_,
        "g_linear_scale": np.asarray(builder.g_linear_scale, dtype=np.float64),
        "e_linear_scale": np.asarray(builder.e_linear_scale, dtype=np.float64),
        "g_rff_scale": np.asarray(builder.g_rff_scale, dtype=np.float64),
        "e_rff_scale": np.asarray(builder.e_rff_scale, dtype=np.float64),
        "interaction_scale": np.asarray(builder.interaction_scale, dtype=np.float64),
        "g_bandwidth": np.asarray(
            builder.g_bandwidth if builder.g_bandwidth is not None else np.nan,
            dtype=np.float64,
        ),
        "e_bandwidth": np.asarray(
            builder.e_bandwidth if builder.e_bandwidth is not None else np.nan,
            dtype=np.float64,
        ),
    }
    for name in ("g_omega", "g_phase", "e_omega", "e_phase"):
        value = getattr(builder, name)
        if value is not None:
            arrays[name] = value
    if builder.has_hybrid_component:
        arrays.update(
            {
                "h_mean": builder.h_standardizer.mean_,
                "h_scale": builder.h_standardizer.scale_,
                "h_linear_scale": np.asarray(
                    builder.h_linear_scale, dtype=np.float64
                ),
            }
        )
    if builder.tensor_sketch is not None:
        for side in ("left", "right"):
            projection = getattr(builder.tensor_sketch, f"{side}_projection")
            arrays[f"tensor_{side}_data"] = projection.data
            arrays[f"tensor_{side}_indices"] = projection.indices
            arrays[f"tensor_{side}_indptr"] = projection.indptr
            arrays[f"tensor_{side}_shape"] = np.asarray(projection.shape, dtype=np.int64)
    np.savez_compressed(path, **arrays)


def _maybe_report_wandb(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    run_dir: Path,
) -> None:
    if not args.wandb:
        return
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        pass
    try:
        import wandb

        project = args.wandb_project or os.getenv("WANDB_PROJECT")
        if not project:
            print("[WARN] W&B requested but WANDB_PROJECT is unset; local artifacts are complete.")
            return
        run = wandb.init(
            project=project,
            entity=args.wandb_entity or os.getenv("WANDB_ENTITY"),
            name=args.wandb_name or f"{args.campaign_id}-{args.cell}-fit",
            group=args.wandb_group or args.campaign_id,
            mode=args.wandb_mode,
            config=_json_safe(manifest["config"]),
        )
        for key, value in manifest["inner_validation_metrics"].items():
            safe = _json_safe(value)
            if isinstance(safe, (int, float)):
                run.summary[f"inner_val/{key}"] = safe
        scalar_metrics = {
            f"inner_val/{key}": float(value)
            for key, value in manifest["inner_validation_metrics"].items()
            if isinstance(value, (int, float, np.integer, np.floating))
            and np.isfinite(value)
        }
        if scalar_metrics:
            run.log(scalar_metrics)
        run.summary["selected_alpha"] = manifest["selected_alpha"]
        run.summary["local_run_dir"] = str(run_dir)
        run.finish()
    except Exception as exc:
        # Tracking must never invalidate already-frozen local scientific output.
        print(f"[WARN] W&B reporting failed after local artifacts were frozen: {exc}")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", choices=CELLS, required=True)
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--data-variant",
        default="complete_current",
        help="Manifest variant for a normalized canonical bundle (ignored for legacy flat CSVs).",
    )
    parser.add_argument(
        "--pair-weighting",
        choices=PAIR_WEIGHTINGS,
        default="replicate",
        help="Fit pair means with physical replicate counts or equal cell weights.",
    )
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--val-scheme", choices=["year", "leo"], default="year")
    parser.add_argument("--val-year", type=int, default=2023)
    parser.add_argument("--train-year-max", type=int, default=2022)
    parser.add_argument("--leo-val-fraction", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--alphas", default="1,10,100,1000,10000")
    parser.add_argument("--interaction-dim", type=int, default=2_048)
    parser.add_argument("--rbf-g-dim", type=int, default=1_024)
    parser.add_argument("--rbf-e-dim", type=int, default=256)
    parser.add_argument("--solver-tol", type=float, default=1e-4)
    parser.add_argument("--solver-max-iter", type=int, default=500)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-name", default=None)
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument("--wandb-mode", default=os.getenv("WANDB_MODE", "online"))
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.campaign_id):
        raise ValueError("campaign-id must be a simple filesystem-safe identifier")
    alphas = [float(part) for part in args.alphas.split(",") if part.strip()]
    if not alphas or any((not math.isfinite(a) or a <= 0) for a in alphas):
        raise ValueError("alphas must be a non-empty comma list of positive finite values")

    run_dir = (args.out_root / args.campaign_id / args.cell).resolve()
    if run_dir.exists() and any(run_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite non-empty run directory {run_dir}; "
            "use a new campaign-id (or --overwrite for a deliberate local test)."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    normalized_layout = (args.data_dir / "manifest.json").is_file()
    train_view: CanonicalVariant | None = None
    test_view: CanonicalVariant | None = None
    test: CanonicalData | None = None
    inner_transform_manifest: dict[str, Any] | None = None
    full_transform_manifest: dict[str, Any] | None = None
    if normalized_layout:
        print(
            f"[INFO] Loading normalized canonical variant {args.data_variant!r} "
            f"from {args.data_dir}",
            flush=True,
        )
        bundle = CanonicalDataBundle(args.data_dir)
        train_view = bundle.load_variant(args.data_variant, "train")
        test_view = bundle.load_variant(args.data_variant, "test")
        # Raw entity values are used only to establish row metadata and split
        # membership.  A separately fitted transform is materialized below for
        # each fitting stage.
        train = canonical_data_from_variant(train_view)
    else:
        print(f"[INFO] Loading legacy flat training features from {args.data_dir}", flush=True)
        train = load_train_data(args.data_dir)
        print(
            f"[INFO] Loading legacy flat unlabelled test features from {args.data_dir}",
            flush=True,
        )
        test = load_canonical_x(args.data_dir, "test")
        if train.marker_columns != test.marker_columns or train.env_columns != test.env_columns:
            raise ValueError("Train/test canonical feature columns differ")

    fit_mask, val_mask, split_details = compute_split_masks(
        train,
        args.val_scheme,
        args.val_year,
        args.train_year_max,
        args.leo_val_fraction,
        args.split_seed,
    )
    if normalized_layout:
        if train_view is None:
            raise AssertionError("Normalized train view was not initialized")
        inner_stage = fit_normalized_stage(train_view, fit_mask)
        inner_train = inner_stage.train
        inner_transform_manifest = {
            "genotype": inner_stage.genotype_provenance,
            "environment": inner_stage.environment_provenance,
            "hybrid_covariate": inner_stage.hybrid_provenance,
        }
    else:
        inner_train = train
    inner_fit_pairs = aggregate_pairs(inner_train, fit_mask)
    inner_val_pairs = aggregate_pairs(inner_train, val_mask)
    print(
        f"[INFO] Inner split physical rows fit={len(inner_fit_pairs.positions):,} "
        f"val={len(inner_val_pairs.positions):,}; cells fit={len(inner_fit_pairs.counts):,} "
        f"val={len(inner_val_pairs.counts):,}",
        flush=True,
    )

    inner_builder = KernelFeatureBuilder(
        args.cell,
        args.interaction_dim,
        args.rbf_g_dim,
        args.rbf_e_dim,
        args.seed,
    ).fit(inner_train, inner_fit_pairs)
    inner_feature_manifest = inner_builder.manifest()
    x_fit = inner_builder.assemble(inner_train, inner_fit_pairs)
    x_val = inner_builder.assemble(inner_train, inner_val_pairs)
    candidate_rows: list[dict[str, Any]] = []
    best: tuple[Ridge, float, float] | None = None
    best_alpha: float | None = None
    best_score = -np.inf
    best_val_frame: pd.DataFrame | None = None
    for alpha in alphas:
        print(f"[INFO] Fitting inner alpha={alpha:g}", flush=True)
        model, target_mean, target_std = fit_ridge(
            x_fit,
            inner_fit_pairs.y_mean,  # type: ignore[arg-type]
            pair_sample_weights(inner_fit_pairs, args.pair_weighting),
            alpha,
            args.solver_tol,
            args.solver_max_iter,
        )
        val_pair_pred = predict_ridge(model, x_val, target_mean, target_std)
        val_frame = prediction_frame(
            inner_train,
            inner_val_pairs,
            val_pair_pred,
            f"kernel_{args.cell}",
            str(run_dir),
            include_actual=True,
        )
        score = metrics(val_frame)
        n_iter = getattr(model, "n_iter_", None)
        if isinstance(n_iter, np.ndarray):
            n_iter = int(np.max(n_iter)) if n_iter.size else None
        candidate_rows.append({"alpha": alpha, "solver_iterations": n_iter, **score})
        macro = score["env_avg_pearson"]
        if np.isfinite(macro) and float(macro) > best_score:
            best = (model, target_mean, target_std)
            best_alpha = alpha
            best_score = float(macro)
            best_val_frame = val_frame
    if best is None or best_alpha is None or best_val_frame is None:
        raise RuntimeError("No alpha produced a finite inner validation macro env-PCC")

    candidates = pd.DataFrame(candidate_rows)
    candidates_path = run_dir / "alpha_candidates.csv"
    inner_val_path = run_dir / "inner_val_predictions.csv"
    candidates.to_csv(candidates_path, index=False)
    best_val_frame.to_csv(inner_val_path, index=False)
    inner_metrics = metrics(best_val_frame)
    del x_fit, x_val, inner_builder, best, best_val_frame, inner_train
    gc.collect()

    # Freeze the selected alpha, then refit preprocessing/maps/ridge on every
    # pre-2024 training row.  Nothing below this line reads a test label.
    full_mask = train.meta["Year"].to_numpy() < 2024
    if normalized_layout:
        if train_view is None or test_view is None:
            raise AssertionError("Normalized train/test views were not initialized")
        full_stage = fit_normalized_stage(
            train_view,
            full_mask,
            test_view=test_view,
        )
        full_train = full_stage.train
        test = full_stage.test
        full_transform_manifest = {
            "genotype": full_stage.genotype_provenance,
            "environment": full_stage.environment_provenance,
            "hybrid_covariate": full_stage.hybrid_provenance,
        }
    else:
        full_train = train
    if test is None:
        raise AssertionError("Unlabelled test features were not initialized")
    full_pairs = aggregate_pairs(full_train, full_mask)
    test_pairs = aggregate_pairs(test, np.ones(test.n_rows, dtype=bool))
    print(
        f"[INFO] Refit selected alpha={best_alpha:g} on "
        f"{len(full_pairs.positions):,} rows/{len(full_pairs.counts):,} cells",
        flush=True,
    )
    full_builder = KernelFeatureBuilder(
        args.cell,
        args.interaction_dim,
        args.rbf_g_dim,
        args.rbf_e_dim,
        args.seed,
    ).fit(full_train, full_pairs)
    x_full = full_builder.assemble(full_train, full_pairs)
    x_test = full_builder.assemble(test, test_pairs)
    final_model, final_mean, final_std = fit_ridge(
        x_full,
        full_pairs.y_mean,  # type: ignore[arg-type]
        pair_sample_weights(full_pairs, args.pair_weighting),
        best_alpha,
        args.solver_tol,
        args.solver_max_iter,
    )
    test_pair_pred = predict_ridge(final_model, x_test, final_mean, final_std)
    test_frame = prediction_frame(
        test,
        test_pairs,
        test_pair_pred,
        f"kernel_{args.cell}",
        str(run_dir),
        include_actual=False,
    )
    if not np.array_equal(test_frame["row_index"].to_numpy(), np.arange(test.n_rows)):
        raise AssertionError("Unscored test predictions lost exact physical row order")

    test_path = run_dir / "test_predictions_unscored.csv"
    model_path = run_dir / "model.npz"
    test_frame.to_csv(test_path, index=False)
    _save_model_npz(model_path, final_model, final_mean, final_std, full_builder)

    if normalized_layout:
        if train_view is None or test_view is None:
            raise AssertionError("Normalized dataset views are missing at manifest time")
        view_pair_fingerprint = hashlib.sha256(
            (
                train_view.dataset_fingerprint
                + "\n"
                + test_view.dataset_fingerprint
            ).encode("utf-8")
        ).hexdigest()
        combined_dataset_fingerprint = str(
            bundle.manifest.get("dataset_fingerprint", "")
        )
        if not combined_dataset_fingerprint:
            raise ValueError("Normalized bundle manifest lacks dataset_fingerprint")
        dataset_manifest = {
            "layout": "normalized_canonical_bundle",
            "variant": args.data_variant,
            "manifest_fingerprint": train_view.manifest_fingerprint,
            "train_dataset_fingerprint": train_view.dataset_fingerprint,
            "test_dataset_fingerprint": test_view.dataset_fingerprint,
            "combined_dataset_fingerprint": combined_dataset_fingerprint,
            "train_test_view_fingerprint": view_pair_fingerprint,
            "row_policy": train_view.row_policy,
            "weather_window": train_view.window,
            "environment_feature_set": train_view.feature_set,
            "hybrid_feature_set": train_view.hybrid_feature_set,
            "hybrid_columns": list(train_view.hybrid_columns),
            "test_target_source_opened_during_fit": False,
        }
        data_files: dict[str, Any] = {
            "bundle_root": str(args.data_dir.resolve()),
            "manifest": {
                "path": str((args.data_dir / "manifest.json").resolve()),
                "sha256": train_view.manifest_fingerprint,
            },
            "targets_test_opened_during_fit": False,
            # Retain the legacy key for downstream audits that predate bundles.
            "y_test_opened_during_fit": False,
        }
    else:
        dataset_manifest = {
            "layout": "legacy_flat_csv",
            "variant": None,
            "manifest_fingerprint": None,
            "combined_dataset_fingerprint": None,
            "hybrid_feature_set": None,
            "hybrid_columns": [],
            "test_target_source_opened_during_fit": False,
        }
        data_files = {
            "X_train": {"path": str((args.data_dir / "X_train.csv").resolve()), "bytes": (args.data_dir / "X_train.csv").stat().st_size},
            "y_train": {"path": str((args.data_dir / "y_train.csv").resolve()), "bytes": (args.data_dir / "y_train.csv").stat().st_size},
            "X_test": {"path": str((args.data_dir / "X_test.csv").resolve()), "bytes": (args.data_dir / "X_test.csv").stat().st_size},
            "y_test_opened_during_fit": False,
        }

    config = {
        "campaign_id": args.campaign_id,
        "cell": args.cell,
        "data_dir": str(args.data_dir.resolve()),
        "data_layout": dataset_manifest["layout"],
        "data_variant": args.data_variant if normalized_layout else None,
        "pair_weighting": args.pair_weighting,
        "alphas": alphas,
        "selected_alpha_metric": "inner_validation_macro_env_pcc",
        "val_scheme": args.val_scheme,
        "val_year": args.val_year,
        "train_year_max": args.train_year_max,
        "leo_val_fraction": args.leo_val_fraction,
        "split_seed": args.split_seed,
        "seed": args.seed,
        "interaction_dim": args.interaction_dim,
        "rbf_g_dim": args.rbf_g_dim,
        "rbf_e_dim": args.rbf_e_dim,
        "solver": "sklearn.Ridge(solver=lsqr)",
        "solver_tol": args.solver_tol,
        "solver_max_iter": args.solver_max_iter,
        "target_scaling": f"{args.pair_weighting}-weighted z-score fitted on training cells",
        "environment_categorical_mode": "drop",
        "marker_columns": len(train.marker_columns),
        "hybrid_covariate_columns": len(train.hybrid_columns),
        "numeric_environment_columns": len(train.env_columns),
    }
    manifest = {
        "schema_version": 2,
        "status": "frozen",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "argv": sys.argv,
        "config": config,
        "dataset": dataset_manifest,
        "split": split_details,
        "selected_alpha": best_alpha,
        "inner_validation_metrics": inner_metrics,
        "inner_feature_map": _json_safe(
            {
                **inner_feature_manifest,
                "fit_rows": len(inner_fit_pairs.positions),
                "val_rows": len(inner_val_pairs.positions),
            }
        ),
        "full_feature_map": _json_safe(full_builder.manifest()),
        "transforms": _json_safe(
            {
                "inner": inner_transform_manifest,
                "full_refit": full_transform_manifest,
                "legacy_behavior": (
                    None
                    if normalized_layout
                    else "entity-unique TrainOnlyStandardizer inside KernelFeatureBuilder"
                ),
            }
        ),
        "row_counts": {
            "train_physical": train.n_rows,
            "train_unique_hybrids": len(train.g_keys),
            "train_unique_envs": len(train.e_keys),
            "full_refit_cells": len(full_pairs.counts),
            "test_physical": test.n_rows,
            "test_cells": len(test_pairs.counts),
        },
        "data_files": data_files,
        "artifacts": {
            "alpha_candidates": {"path": candidates_path.name, "sha256": sha256_file(candidates_path)},
            "inner_val_predictions": {"path": inner_val_path.name, "sha256": sha256_file(inner_val_path)},
            "test_predictions_unscored": {"path": test_path.name, "sha256": sha256_file(test_path)},
            "model": {"path": model_path.name, "sha256": sha256_file(model_path)},
        },
        "git": _git_provenance(Path(__file__).resolve().parents[1]),
        "slurm": {
            "job_id": os.getenv("SLURM_JOB_ID"),
            "array_job_id": os.getenv("SLURM_ARRAY_JOB_ID"),
            "array_task_id": os.getenv("SLURM_ARRAY_TASK_ID"),
        },
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    manifest_path = run_dir / "fit_manifest.json"
    with manifest_path.open("w") as handle:
        json.dump(_json_safe(manifest), handle, indent=2, sort_keys=True)

    print(f"[INFO] Frozen fit: {manifest_path}")
    print(f"[INFO] Inner macro env-PCC: {inner_metrics['env_avg_pearson']:.6f}")
    print(f"[INFO] Unscored test predictions: {test_path}")
    _maybe_report_wandb(args, manifest, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
