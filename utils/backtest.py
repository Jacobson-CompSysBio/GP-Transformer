"""Folds over historical rows (val_scheme='backtest'): which X_train rows train and which are held out.

An assignments file (scripts/build_forward_folds.py) lists, per fold_id, the zero-based physical
X_train rows in each role: 'train' rows are trained on (inner LEO splits them for monitoring),
'validation' rows are held out and scored once training ends. Rows are keyed by position, not
id, because replicated plots share ids in G2F data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

VALID_ROLES = {"train", "validation"}


def load_backtest_fold_masks(
    assignments_path: str | Path,
    fold_id: str,
    n_rows: int,
    ids: pd.Series | None = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """Boolean masks over the physical X_train rows for one fold's 'train' and 'validation' roles.

    If the assignments carry an id column and ids (X_train's id column in physical order) is
    given, every assigned row's id must match: that catches assignments built for another file.
    """
    path = Path(assignments_path).expanduser()
    fold_id = str(fold_id).strip()
    assignments = pd.read_csv(path)
    missing = {"fold_id", "row_index", "role"} - set(assignments.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    fold = assignments[assignments["fold_id"].astype(str).str.strip() == fold_id].copy()
    if fold.empty:
        raise ValueError(f"{path}: fold_id={fold_id!r} has no rows")
    fold["role"] = fold["role"].astype(str).str.strip().str.lower()
    if set(fold["role"]) != VALID_ROLES:
        raise ValueError(f"fold {fold_id!r}: roles {sorted(set(fold['role']))}, expected {sorted(VALID_ROLES)}")

    index = fold["row_index"].to_numpy(dtype=np.int64)
    if index.min() < 0 or index.max() >= n_rows:
        raise ValueError(f"fold {fold_id!r}: row_index outside [0, {n_rows - 1}]")
    if fold.duplicated(["role", "row_index"]).any():
        raise ValueError(f"fold {fold_id!r}: duplicate role/row_index assignments")
    if ids is not None and "id" in fold.columns:
        if (np.asarray(ids, dtype=str)[index] != fold["id"].astype(str).to_numpy()).any():
            raise ValueError(f"fold {fold_id!r}: ids do not match X_train; the assignments were built "
                             "for a different data file")

    masks = {role: np.zeros(int(n_rows), dtype=bool) for role in VALID_ROLES}
    for role in VALID_ROLES:
        masks[role][fold.loc[fold["role"] == role, "row_index"].to_numpy(dtype=np.int64)] = True
    if (masks["train"] & masks["validation"]).any():
        raise ValueError(f"fold {fold_id!r}: a row is both trained on and held out")
    info: Dict[str, object] = {
        "assignments_path": str(path.resolve()),
        "fold_id": fold_id,
        "n_train_rows": int(masks["train"].sum()),
        "n_validation_rows": int(masks["validation"].sum()),
    }
    return masks, info


def order_outer_predictions(gathered: pd.DataFrame, meta: pd.DataFrame, actual: np.ndarray) -> pd.DataFrame:
    """Join predictions gathered from every rank back onto the held-out rows, in dataset order.

    Every held-out row must be predicted exactly once.
    """
    if gathered["row_index"].duplicated().any():
        raise ValueError("a held-out row was predicted more than once")
    if set(gathered["row_index"]) != set(meta["row_index"]):
        raise ValueError("gathered predictions do not cover exactly the held-out rows")
    ordered = meta.reset_index(drop=True).merge(gathered, on="row_index", how="left", validate="one_to_one")
    ordered["Actual"] = np.asarray(actual, dtype=float)
    return ordered
