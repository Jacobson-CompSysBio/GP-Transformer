"""PARaBra, the 2024 G2F competition winner, in Python: full-rank MegaSEM (bWGR ZSEMF).

Each environment is its own trait. A Gaussian marker kernel feeds one variance-ridge
fit per environment (first stage); the fitted values' singular vectors feed a second
ridge per environment. A new environment is predicted as the mean fitted score over
the training environments of its state (first two characters of Env). No environment
inputs are used.

The model code is the August 2026 reproduction from branch mega-sem (04c9054), which
scored 0.4385 macro env-PCC on 2024 against the published 0.437. Sources: the author's
demo/megasem.R (github.com/alenxav/G2F @ ad76bfc) and bWGR's ZSEMF/EigenGAU C++ code
(github.com/alenxav/bWGR @ 7ea65a5). build_response and predict_rows generalize its
2014-2023 -> 2024 setup to any year.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import linalg


ProgressFn = Callable[[str], None]


@dataclass(frozen=True)
class RidgeResult:
    """Store one variance-ridge fit."""

    predictions: np.ndarray
    intercept: float
    h2: float
    iterations: int
    ridge: float
    converged: bool


@dataclass(frozen=True)
class MegaSEMResult:
    """Store the full-rank MegaSEM predictions and fit facts."""

    predictions: np.ndarray
    first_stage: list[dict[str, float | int | bool | str]]
    second_stage: list[dict[str, float | int | bool | str]]
    singular_values: np.ndarray


def mean_impute_markers(markers: np.ndarray) -> tuple[np.ndarray, int]:
    """Replace each missing marker value with its column mean."""

    values = np.asarray(markers, dtype=np.float32).copy()
    missing = np.isnan(values)
    missing_count = int(missing.sum())
    if not missing_count:
        return values, 0

    means = np.nanmean(values, axis=0)
    if np.isnan(means).any():
        bad = np.flatnonzero(np.isnan(means))
        raise ValueError(f"Marker columns have no finite values: {bad[:10].tolist()}")
    rows, columns = np.nonzero(missing)
    values[rows, columns] = means[columns]
    return values, missing_count


def author_gaussian_kernel(markers: np.ndarray, phi: float = 1.0) -> tuple[np.ndarray, float]:
    """Create the bWGR EigenGAU kernel used by the author code."""

    values = np.asarray(markers, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] < 2:
        raise ValueError("The marker matrix must contain at least two rows.")
    if not np.isfinite(values).all():
        raise ValueError("The marker matrix contains a nonfinite value.")
    if not np.isfinite(phi) or phi <= 0:
        raise ValueError("phi must be positive and finite.")

    row_norms = np.einsum("ij,ij->i", values, values, dtype=np.float64).astype(np.float32)
    kernel = np.empty((values.shape[0], values.shape[0]), dtype=np.float32)
    np.matmul(values, values.T, out=kernel)
    kernel *= np.float32(-2.0)
    kernel += row_norms[:, None]
    kernel += row_norms[None, :]
    np.maximum(kernel, np.float32(0.0), out=kernel)
    np.sqrt(kernel, out=kernel)
    np.fill_diagonal(kernel, np.float32(0.0))

    count = values.shape[0] * (values.shape[0] - 1)
    mean_distance = float(kernel.sum(dtype=np.float64) / count)
    if not np.isfinite(mean_distance) or mean_distance <= 0:
        raise ValueError("The mean marker distance must be positive and finite.")

    kernel *= np.float32(-phi / mean_distance)
    np.exp(kernel, out=kernel)
    np.fill_diagonal(kernel, np.float32(1.0))
    return kernel, mean_distance


def kernel_feature_gram(kernel: np.ndarray) -> np.ndarray:
    """Create the feature Gram matrix that matches bWGR K2X."""

    values = np.asarray(kernel, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("The kernel must be a square matrix.")
    gram = np.empty_like(values)
    np.matmul(values, values.T, out=gram)
    return gram


def _ridge_updates(
    eigenvalues: np.ndarray,
    signal: np.ndarray,
    y_centered: np.ndarray,
    trace_xsx: float,
    fit_weights: np.ndarray,
    change_weights: np.ndarray,
    df0: float,
    tolerance: float,
    max_iterations: int,
) -> tuple[np.ndarray, float, float, int, bool]:
    """Solve the bWGR variance-ridge fixed point in a spectral basis."""

    n = y_centered.size
    vy = float(y_centered @ y_centered / (n - 1))
    msx = trace_xsx / (n - 1)
    if vy <= 0 or not np.isfinite(vy):
        raise ValueError("The response variance must be positive and finite.")
    if msx <= 0 or not np.isfinite(msx):
        raise ValueError("The feature variance must be positive and finite.")

    ve = 0.5 * vy
    vb = 0.5 * vy / msx
    ve0 = ve * df0
    vb0 = vb * df0
    ridge = ve / vb
    old_rotated = np.zeros_like(signal)
    converged = False

    for iteration in range(1, max_iterations + 1):
        rotated = signal / (eigenvalues + ridge)
        fitted_inner = float((fit_weights * rotated) @ signal)

        ve = (float(y_centered @ y_centered) - fitted_inner + ve0) / (n + df0)
        vb = (fitted_inner + vb0) / (trace_xsx + df0)
        ve = max(ve, np.finfo(np.float64).tiny)
        vb = max(vb, np.finfo(np.float64).tiny)
        new_ridge = ve / vb

        delta = rotated - old_rotated
        change = float((delta * change_weights) @ delta)
        old_rotated = rotated
        ridge = new_ridge
        if not np.isfinite(change) or change < tolerance:
            converged = bool(np.isfinite(change))
            break

    h2 = 1.0 - ve / vy
    return rotated, float(h2), float(ridge), iteration, converged


def fit_variance_ridge_dual(
    gram_observed: np.ndarray,
    gram_cross: np.ndarray,
    response: np.ndarray,
    *,
    df0: float = 20.0,
    tolerance: float = 1e-6,
    max_iterations: int = 100,
) -> RidgeResult:
    """Fit one bWGR variance-ridge model through its sample Gram matrix."""

    y = np.asarray(response, dtype=np.float64)
    observed = np.asarray(gram_observed, dtype=np.float64)
    cross = np.asarray(gram_cross)
    n = y.size
    if n < 2 or observed.shape != (n, n) or cross.shape[1] != n:
        raise ValueError("The dual ridge matrix shapes do not agree.")
    if not np.isfinite(y).all() or not np.isfinite(observed).all():
        raise ValueError("The dual ridge inputs contain a nonfinite value.")

    intercept = float(y.mean())
    y_centered = y - intercept
    row_mean = observed.mean(axis=1, keepdims=True)
    centered = observed - row_mean - row_mean.T + float(observed.mean())
    centered = 0.5 * (centered + centered.T)
    trace_xsx = float(np.trace(centered))

    eigenvalues, eigenvectors = linalg.eigh(
        centered,
        overwrite_a=True,
        check_finite=False,
        driver="evd",
    )
    eigenvalues = np.maximum(eigenvalues, 0.0)
    signal = eigenvectors.T @ y_centered
    rotated, h2, ridge, iterations, converged = _ridge_updates(
        eigenvalues,
        signal,
        y_centered,
        trace_xsx,
        eigenvalues,
        eigenvalues,
        df0,
        tolerance,
        max_iterations,
    )

    alpha = eigenvectors @ rotated
    alpha -= alpha.mean()
    alpha_for_product = alpha.astype(cross.dtype, copy=False)
    genetic = np.asarray(cross @ alpha_for_product, dtype=np.float64)
    return RidgeResult(
        predictions=genetic,
        intercept=intercept,
        h2=h2,
        iterations=iterations,
        ridge=ridge,
        converged=converged,
    )


def fit_variance_ridge_primal(
    features_observed: np.ndarray,
    features_predict: np.ndarray,
    response: np.ndarray,
    *,
    df0: float = 20.0,
    tolerance: float = 1e-6,
    max_iterations: int = 100,
) -> RidgeResult:
    """Fit one bWGR variance-ridge model through its feature matrix."""

    y = np.asarray(response, dtype=np.float64)
    observed = np.asarray(features_observed, dtype=np.float64)
    predict = np.asarray(features_predict, dtype=np.float64)
    n = y.size
    if n < 2 or observed.shape[0] != n or predict.shape[1] != observed.shape[1]:
        raise ValueError("The primal ridge matrix shapes do not agree.")
    if not np.isfinite(y).all() or not np.isfinite(observed).all():
        raise ValueError("The primal ridge inputs contain a nonfinite value.")

    intercept = float(y.mean())
    y_centered = y - intercept
    centered = observed - observed.mean(axis=0, keepdims=True)
    xtx = centered.T @ centered
    xtx = 0.5 * (xtx + xtx.T)
    trace_xsx = float(np.trace(xtx))

    eigenvalues, eigenvectors = linalg.eigh(
        xtx,
        overwrite_a=True,
        check_finite=False,
        driver="evd",
    )
    eigenvalues = np.maximum(eigenvalues, 0.0)
    tilde = centered.T @ y_centered
    signal = eigenvectors.T @ tilde
    rotated, h2, ridge, iterations, converged = _ridge_updates(
        eigenvalues,
        signal,
        y_centered,
        trace_xsx,
        np.ones_like(eigenvalues),
        np.ones_like(eigenvalues),
        df0,
        tolerance,
        max_iterations,
    )

    coefficients = eigenvectors @ rotated
    predictions = predict @ coefficients + intercept
    return RidgeResult(
        predictions=np.asarray(predictions, dtype=np.float64),
        intercept=intercept,
        h2=h2,
        iterations=iterations,
        ridge=ridge,
        converged=converged,
    )


def fit_full_rank_megasem(
    response: np.ndarray,
    feature_gram: np.ndarray,
    fit_indices: np.ndarray,
    trait_names: Sequence[str],
    *,
    progress: ProgressFn | None = None,
) -> MegaSEMResult:
    """Fit the full-rank ZSEMF model with an exact spectral ridge solver."""

    y = np.asarray(response, dtype=np.float64)
    gram = np.asarray(feature_gram, dtype=np.float32)
    indices = np.asarray(fit_indices, dtype=np.int64)
    if y.ndim != 2 or len(trait_names) != y.shape[1]:
        raise ValueError("The response matrix and trait names do not agree.")
    if indices.size != y.shape[0]:
        raise ValueError("The fit index count does not match the response rows.")
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1]:
        raise ValueError("The feature Gram matrix must be square.")
    if indices.min() < 0 or indices.max() >= gram.shape[0]:
        raise ValueError("A fit index is outside the feature Gram matrix.")

    n_all = gram.shape[0]
    trait_count = y.shape[1]
    first_predictions = np.empty((n_all, trait_count), dtype=np.float32)
    first_facts: list[dict[str, float | int | bool | str]] = []

    for column, name in enumerate(trait_names):
        valid = np.isfinite(y[:, column])
        observed_indices = indices[valid]
        cross = gram[:, observed_indices]
        observed_gram = np.asarray(cross[observed_indices, :], dtype=np.float64)
        fit = fit_variance_ridge_dual(observed_gram, cross, y[valid, column])
        first_predictions[:, column] = fit.predictions.astype(np.float32)
        first_facts.append(
            {
                "trait": str(name),
                "observed": int(valid.sum()),
                "h2": fit.h2,
                "iterations": fit.iterations,
                "ridge": fit.ridge,
                "converged": fit.converged,
            }
        )
        if progress and ((column + 1) % 10 == 0 or column + 1 == trait_count):
            progress(f"First ZSEMF stage: {column + 1}/{trait_count} traits")

    first_fit = np.asarray(first_predictions[indices, :], dtype=np.float64)
    _, singular_values, right_vectors_t = linalg.svd(
        first_fit,
        full_matrices=False,
        check_finite=False,
        lapack_driver="gesdd",
    )
    right_vectors = right_vectors_t.T
    latent_all = np.asarray(first_predictions, dtype=np.float64) @ right_vectors
    latent_fit = latent_all[indices, :]

    predictions = np.empty((n_all, trait_count), dtype=np.float32)
    second_facts: list[dict[str, float | int | bool | str]] = []
    for column, name in enumerate(trait_names):
        valid = np.isfinite(y[:, column])
        fit = fit_variance_ridge_primal(latent_fit[valid, :], latent_all, y[valid, column])
        predictions[:, column] = fit.predictions.astype(np.float32)
        second_facts.append(
            {
                "trait": str(name),
                "observed": int(valid.sum()),
                "h2": fit.h2,
                "iterations": fit.iterations,
                "ridge": fit.ridge,
                "converged": fit.converged,
            }
        )
        if progress and ((column + 1) % 10 == 0 or column + 1 == trait_count):
            progress(f"Second ZSEMF stage: {column + 1}/{trait_count} traits")

    return MegaSEMResult(
        predictions=predictions,
        first_stage=first_facts,
        second_stage=second_facts,
        singular_values=singular_values,
    )


def aggregate_state_predictions(
    environment_predictions: np.ndarray,
    environment_names: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    """Average environment predictions within each two-character state key."""

    values = np.asarray(environment_predictions)
    if values.ndim != 2 or values.shape[1] != len(environment_names):
        raise ValueError("The environment prediction shape does not agree with its names.")
    states = list(dict.fromkeys(str(name)[:2] for name in environment_names))
    output = np.empty((values.shape[0], len(states)), dtype=np.float32)
    names = np.asarray([str(name)[:2] for name in environment_names])
    for column, state in enumerate(states):
        output[:, column] = values[:, names == state].mean(axis=1)
    return output, states


def read_genotypes(path) -> pd.DataFrame:
    """The numerical hybrid genotype file: one row per hybrid, markers coded 0 / 0.5 / 1."""
    genotype = pd.read_csv(path, sep="\t", skiprows=1, index_col=0, na_values=["NA"])
    genotype.index = genotype.index.astype(str)
    if not genotype.index.is_unique:
        raise ValueError(f"{path}: hybrid names are not unique")
    return genotype.astype(np.float32, copy=False)


def build_response(
    traits: pd.DataFrame,
    before_year: int,
    states: set[str],
    genotyped: pd.Index,
    min_observations: int = 100,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Hybrid x environment yields for every training environment in the target states.

    traits holds the raw plot rows (Env, Year, Hybrid, Yield_Mg_ha). As in the author
    code: plot yields are averaged per hybrid and environment, a cell with any missing
    plot stays missing (R's mean), environments need more than min_observations hybrids,
    and each environment is z-scored.
    """
    years = pd.to_numeric(traits["Year"], errors="raise").astype(int)
    part = traits.loc[(years < before_year) & traits["Env"].astype(str).str[:2].isin(states)]
    grouped = part.groupby(["Hybrid", "Env"], sort=True)["Yield_Mg_ha"]
    plot_means = grouped.mean()
    incomplete = grouped.count() < grouped.size()
    plot_means.loc[incomplete] = np.nan
    response = plot_means.unstack("Env")
    response = response.loc[:, response.notna().sum(axis=0) > min_observations]
    response = (response - response.mean(axis=0)) / response.std(axis=0, ddof=1)
    response = response.loc[response.index.isin(genotyped)]
    if response.empty or response.isna().all(axis=0).any():
        raise ValueError(f"no usable training environments before {before_year}")
    facts = {
        "candidate_environments": int(part["Env"].nunique()),
        "environments": int(response.shape[1]),
        "fit_hybrids": int(response.shape[0]),
        "observed_cells": int(response.notna().sum().sum()),
        "cells_with_missing_plots": int(incomplete.sum()),
    }
    return response, facts


def predict_rows(
    environment_predictions: np.ndarray,
    environment_names: Sequence[str],
    hybrid_names: pd.Index,
    env: pd.Series,
    hybrid: pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Each row's prediction: its hybrid's mean fitted score over its state's environments.

    A state with no training environment, which 2024 never has, gets the mean over all
    fitted environments. Returns the predictions and a mask of the rows that used it.
    """
    state_predictions, states = aggregate_state_predictions(environment_predictions, environment_names)
    overall = np.asarray(environment_predictions, dtype=np.float64).mean(axis=1)
    rows = hybrid_names.get_indexer(hybrid.astype(str))
    if (rows < 0).any():
        raise ValueError(f"hybrids without genotypes: {sorted(set(hybrid[rows < 0]))[:5]}")
    columns = pd.Index(states).get_indexer(env.astype(str).str[:2])
    fallback = columns < 0
    pred = np.where(fallback, overall[rows], state_predictions[rows, np.maximum(columns, 0)])
    return pred.astype(np.float64), fallback
