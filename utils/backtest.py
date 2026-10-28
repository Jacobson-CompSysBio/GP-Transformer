"""Validated row-index selection and scoring for target-backtest folds."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


REQUIRED_ASSIGNMENT_COLUMNS = {"fold_id", "row_index", "role"}
VALID_ROLES = {"train", "validation"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fold_assignment_sha256(fold: pd.DataFrame) -> str:
    """Fingerprint normalized fold contents independently of CSV compression."""
    normalized = (
        fold.loc[:, ["fold_id", "row_index", "role"]]
        .sort_values(["role", "row_index"], kind="stable")
        .reset_index(drop=True)
    )
    payload = normalized.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_backtest_fold_masks(
    assignments_path: str | Path,
    fold_id: str,
    n_rows: int,
    ids: pd.Series | None = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """Load one fold and return boolean masks over physical X_train row positions.

    ``row_index`` is the zero-based physical data-row position after the CSV header.
    It is intentionally independent of ``id``, which is duplicated in G2F data.
    If the assignments carry an ``id`` column and ``ids`` (the X_train id column in
    physical order) is given, every assigned row's id must match, which catches
    assignments built against a different data directory.
    """
    path = Path(assignments_path).expanduser()
    fold_id = str(fold_id).strip()
    if not fold_id:
        raise ValueError("backtest_fold_id must be non-empty")
    if not path.is_file():
        raise FileNotFoundError(f"Backtest assignments file not found: {path}")
    if int(n_rows) <= 0:
        raise ValueError(f"n_rows must be positive, got {n_rows}")

    assignments = pd.read_csv(path)
    missing = REQUIRED_ASSIGNMENT_COLUMNS - set(assignments.columns)
    if missing:
        raise ValueError(
            f"Backtest assignments are missing required columns: {sorted(missing)}"
        )
    has_ids = "id" in assignments.columns
    assignments = assignments.loc[:, ["fold_id", "row_index", "role"] + (["id"] if has_ids else [])].copy()
    assignments["fold_id"] = assignments["fold_id"].astype(str).str.strip()
    fold = assignments.loc[assignments["fold_id"] == fold_id].copy()
    if fold.empty:
        raise ValueError(f"Backtest fold_id={fold_id!r} has no assignment rows")

    fold["role"] = fold["role"].astype(str).str.strip().str.lower()
    invalid_roles = sorted(set(fold["role"]) - VALID_ROLES)
    if invalid_roles:
        raise ValueError(
            f"Backtest fold_id={fold_id!r} has invalid role values: {invalid_roles}; "
            f"expected {sorted(VALID_ROLES)}"
        )

    numeric = pd.to_numeric(fold["row_index"], errors="coerce")
    if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(f"Backtest fold_id={fold_id!r} has non-numeric row_index values")
    rounded = np.floor(numeric.to_numpy(dtype=float))
    if not np.array_equal(numeric.to_numpy(dtype=float), rounded):
        raise ValueError(f"Backtest fold_id={fold_id!r} has non-integer row_index values")
    fold["row_index"] = rounded.astype(np.int64)

    duplicate_role_rows = fold.duplicated(["role", "row_index"], keep=False)
    if duplicate_role_rows.any():
        examples = fold.loc[duplicate_role_rows, ["role", "row_index"]].head(3)
        raise ValueError(
            f"Backtest fold_id={fold_id!r} has duplicate role/row_index assignments: "
            f"{examples.to_dict('records')}"
        )

    train_indexes = set(fold.loc[fold["role"] == "train", "row_index"].tolist())
    validation_indexes = set(
        fold.loc[fold["role"] == "validation", "row_index"].tolist()
    )
    overlap = sorted(train_indexes & validation_indexes)
    if overlap:
        raise ValueError(
            f"Backtest fold_id={fold_id!r} has train/validation row_index overlap; "
            f"examples: {overlap[:3]}"
        )
    if not train_indexes:
        raise ValueError(f"Backtest fold_id={fold_id!r} has an empty train role")
    if not validation_indexes:
        raise ValueError(f"Backtest fold_id={fold_id!r} has an empty validation role")

    indexes = fold["row_index"].to_numpy(dtype=np.int64)
    out_of_range = indexes[(indexes < 0) | (indexes >= int(n_rows))]
    if len(out_of_range):
        raise ValueError(
            f"Backtest fold_id={fold_id!r} has row_index outside [0, {int(n_rows) - 1}]; "
            f"examples: {sorted(set(out_of_range.tolist()))[:3]}"
        )
    if has_ids and ids is not None:
        source_ids = np.asarray(ids, dtype=str)
        if len(source_ids) != int(n_rows):
            raise ValueError(f"ids length {len(source_ids)} does not match n_rows={int(n_rows)}")
        mismatch = source_ids[indexes] != fold["id"].astype(str).to_numpy()
        if mismatch.any():
            bad = fold.loc[mismatch, ["row_index", "id"]].head(3).to_dict("records")
            raise ValueError(
                f"Backtest fold_id={fold_id!r} ids do not match X_train at row_index; "
                f"assignments were built for a different data file. Examples: {bad}"
            )

    masks = {
        "train": np.zeros(int(n_rows), dtype=bool),
        "validation": np.zeros(int(n_rows), dtype=bool),
    }
    masks["train"][sorted(train_indexes)] = True
    masks["validation"][sorted(validation_indexes)] = True
    info: Dict[str, object] = {
        "assignments_path": str(path.resolve()),
        "assignments_file_sha256": _sha256_file(path),
        "fold_assignments_sha256": _fold_assignment_sha256(fold),
        "fold_id": fold_id,
        "row_key": "zero-based physical X_train row_index",
        "n_source_rows": int(n_rows),
        "n_train_rows": int(masks["train"].sum()),
        "n_validation_rows": int(masks["validation"].sum()),
    }
    return masks, info


def validate_and_order_outer_predictions(
    gathered: pd.DataFrame,
    expected_meta: pd.DataFrame,
    actual: np.ndarray | pd.Series,
) -> pd.DataFrame:
    """Deduplicate padded DDP output and restore exact physical-row ordering.

    ``DistributedSampler(drop_last=False)`` pads its index list when the dataset
    length is not divisible by the number of ranks. Those duplicate predictions
    are allowed only when they agree numerically. Missing, unexpected, or
    duplicated expected physical rows are fatal because an OOF artifact must be
    a one-to-one representation of the manifest's outer validation role.
    """
    required_pred = {"row_index", "Pred", "RankPred"}
    required_meta = {"row_index", "id", "Env", "Hybrid"}
    missing_pred = required_pred - set(gathered.columns)
    missing_meta = required_meta - set(expected_meta.columns)
    if missing_pred:
        raise ValueError(f"Gathered outer predictions are missing columns: {sorted(missing_pred)}")
    if missing_meta:
        raise ValueError(f"Expected outer metadata are missing columns: {sorted(missing_meta)}")

    expected = expected_meta.copy().reset_index(drop=True)
    if expected.empty:
        raise ValueError("Expected outer validation metadata are empty")
    if expected["row_index"].duplicated().any():
        dupes = expected.loc[expected["row_index"].duplicated(False), "row_index"].head(3)
        raise ValueError(
            "Expected outer validation row_index values are duplicated: "
            f"{dupes.astype(int).tolist()}"
        )
    expected["row_index"] = pd.to_numeric(expected["row_index"], errors="raise").astype(np.int64)

    pred = gathered.loc[:, ["row_index", "Pred", "RankPred"]].copy()
    pred["row_index"] = pd.to_numeric(pred["row_index"], errors="raise").astype(np.int64)
    for col in ("Pred", "RankPred"):
        pred[col] = pd.to_numeric(pred[col], errors="coerce")
        if not np.isfinite(pred[col].to_numpy(dtype=float)).all():
            raise ValueError(f"Gathered outer predictions contain non-finite {col} values")

    duplicate_rows = pred[pred["row_index"].duplicated(False)]
    for row_index, group in duplicate_rows.groupby("row_index", sort=False):
        for col in ("Pred", "RankPred"):
            values = group[col].to_numpy(dtype=float)
            if not np.allclose(values, values[0], rtol=1e-6, atol=1e-6):
                raise ValueError(
                    "Padded DDP predictions disagree for physical "
                    f"row_index={int(row_index)} ({col})"
                )
    pred = pred.drop_duplicates("row_index", keep="first")

    expected_rows = set(expected["row_index"].astype(int))
    predicted_rows = set(pred["row_index"].astype(int))
    missing = sorted(expected_rows - predicted_rows)
    unexpected = sorted(predicted_rows - expected_rows)
    if missing or unexpected:
        raise ValueError(
            "Outer prediction row coverage does not match the manifest role: "
            f"missing={missing[:3]}, unexpected={unexpected[:3]}"
        )

    actual_array = np.asarray(actual, dtype=float).reshape(-1)
    if len(actual_array) != len(expected):
        raise ValueError(
            f"Outer actual/metadata length mismatch: actual={len(actual_array)}, "
            f"metadata={len(expected)}"
        )
    if not np.isfinite(actual_array).all():
        raise ValueError("Outer validation labels contain non-finite values")

    expected["__order"] = np.arange(len(expected), dtype=np.int64)
    ordered = expected.merge(pred, on="row_index", how="left", validate="one_to_one")
    ordered = ordered.sort_values("__order", kind="stable").drop(columns="__order")
    ordered["Actual"] = actual_array
    return ordered.reset_index(drop=True)


def calculate_outer_metrics(predictions: pd.DataFrame) -> Dict[str, object]:
    """Compute eval.py-compatible raw-scale outer-fold summary metrics."""
    required = {"Env", "Actual", "Pred"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Outer predictions are missing metric columns: {sorted(missing)}")

    frame = predictions.loc[:, ["Env", "Actual", "Pred"]].copy()
    frame["Actual"] = pd.to_numeric(frame["Actual"], errors="coerce")
    frame["Pred"] = pd.to_numeric(frame["Pred"], errors="coerce")
    finite = np.isfinite(frame["Actual"].to_numpy()) & np.isfinite(frame["Pred"].to_numpy())
    if not finite.all() or not finite.any():
        raise ValueError("Outer predictions must contain finite Actual/Pred pairs for every row")

    def safe_pcc(group: pd.DataFrame) -> float:
        actual_values = group["Actual"].to_numpy(dtype=float)
        pred_values = group["Pred"].to_numpy(dtype=float)
        if len(group) < 2 or np.allclose(actual_values, actual_values[0]) or np.allclose(pred_values, pred_values[0]):
            return np.nan
        return float(np.corrcoef(actual_values, pred_values)[0, 1])

    grouped = list(frame.groupby("Env", sort=False))
    pcc_rows = []
    mse_rows = []
    for env, group in grouped:
        pcc = safe_pcc(group)
        mse = float(np.mean((group["Actual"].to_numpy() - group["Pred"].to_numpy()) ** 2))
        if np.isfinite(pcc):
            pcc_rows.append((str(env), int(len(group)), pcc))
        mse_rows.append((str(env), int(len(group)), mse))
    if not pcc_rows:
        raise ValueError("Outer validation has no environment with a defined Pearson correlation")

    pcc_values = np.asarray([row[2] for row in pcc_rows], dtype=float)
    pcc_counts = np.asarray([row[1] for row in pcc_rows], dtype=float)
    mse_values = np.asarray([row[2] for row in mse_rows], dtype=float)
    mse_counts = np.asarray([row[1] for row in mse_rows], dtype=float)
    actual_values = frame["Actual"].to_numpy(dtype=float)
    pred_values = frame["Pred"].to_numpy(dtype=float)
    global_pcc = (
        float(np.corrcoef(actual_values, pred_values)[0, 1])
        if len(frame) >= 2
        and not np.allclose(actual_values, actual_values[0])
        and not np.allclose(pred_values, pred_values[0])
        else None
    )
    return {
        "metric_name": "macro_env_pcc",
        "metric": float(pcc_values.mean()),
        "env_pcc": float(pcc_values.mean()),
        "env_pcc_weighted": float(np.average(pcc_values, weights=pcc_counts)),
        "env_mse": float(mse_values.mean()),
        "env_mse_weighted": float(np.average(mse_values, weights=mse_counts)),
        "global_pcc": global_pcc,
        "global_mse": float(np.mean((actual_values - pred_values) ** 2)),
        "n_rows": int(len(frame)),
        "n_envs": int(frame["Env"].astype(str).nunique()),
        "n_envs_with_defined_pcc": int(len(pcc_rows)),
    }
