"""Shared scoring for every model the paper reports.

The G2F metric is macro env-PCC: the Pearson correlation between observed and
predicted yield within each environment, averaged uniformly over environments.
Plot replicates are averaged to one yield pair per environment and hybrid before
scoring. Env-MSE averages each environment's mean squared error equally.

Undefined environments. r is undefined when the predictions (or the yields) are
constant within an environment: a tester-only model in an environment grown with
one tester, a site-mean model everywhere. Two policies:

  'zero'  score those environments as r = 0 (a constant prediction carries no
          ranking information), so every model averages over the same environments.
          This is the default for model comparison tables.
  'drop'  leave them out of the mean, as scripts/eval.py does. A model can then
          look better by being scored on fewer environments, so report
          n_envs_defined next to it.

Uncertainty. Intervals come from a bootstrap that resamples environments and,
when a model has several seeds, resamples seeds too, so the interval covers both
which environments happened to be in the test year and seed-to-seed variation.
Paired differences use the same environment draws for both models.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from utils.data_integrity import extract_hybrid_series, split_hybrid_parents

UNDEFINED_POLICIES = ("zero", "drop")
PRED_COLUMN_CANDIDATES = ("Pred", "pred", "prediction", "ensemble_pred")
ACTUAL_COLUMN_CANDIDATES = ("Actual", "y_true", "actual")


# ---------------------------------------------------------------------------
# per-environment metrics
# ---------------------------------------------------------------------------

def safe_pcc(actual: np.ndarray, pred: np.ndarray) -> float:
    """Pearson r, or NaN when fewer than two rows or either side is constant."""
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if len(actual) < 2 or np.all(actual == actual[0]) or np.all(pred == pred[0]):
        return float("nan")
    return float(np.corrcoef(actual, pred)[0, 1])


def per_env_table(frame: pd.DataFrame, *, rank_only: bool = False) -> pd.DataFrame:
    """Return the number of scored pairs, Pearson r, and MSE per environment."""
    return _per_env_table(scoring_pairs(frame), rank_only=rank_only)


def scoring_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """Average plot replicates when hybrid IDs are available."""
    missing = {"Env", "Actual", "Pred"} - set(frame.columns)
    if missing:
        raise ValueError(f"predictions are missing columns {sorted(missing)}")
    keys = ["Env", "Hybrid"] if "Hybrid" in frame else ["Env"]
    pairs = frame.loc[:, [*keys, "Actual", "Pred"]].copy()
    if pairs[keys].isna().any().any():
        raise ValueError("scoring keys must be present on every row")
    for column in ("Actual", "Pred"):
        pairs[column] = pd.to_numeric(pairs[column], errors="coerce").astype(float)
    if not np.isfinite(pairs[["Actual", "Pred"]].to_numpy()).all():
        raise ValueError("predictions must have finite Actual and Pred on every row")
    if "Hybrid" in pairs and pairs.duplicated(keys).any():
        groups = pairs.groupby(keys, sort=False, observed=True)[["Actual", "Pred"]]
        minimum = groups.min()
        # Averaging different numbers of identical values can round differently.
        pairs = groups.mean().where(minimum.ne(groups.max()), minimum).reset_index()
    return pairs


def _per_env_table(pairs: pd.DataFrame, *, rank_only: bool = False) -> pd.DataFrame:
    actual = pairs["Actual"].to_numpy()
    pred = pairs["Pred"].to_numpy()
    rows = []
    for env, index in pairs.groupby("Env", sort=True, observed=True).indices.items():
        a, p = actual[index], pred[index]
        rows.append({
            "Env": str(env),
            "n": int(len(index)),
            "pcc": safe_pcc(a, p),
            "mse": float("nan") if rank_only else float(np.mean((a - p) ** 2)),
        })
    return pd.DataFrame(rows, columns=["Env", "n", "pcc", "mse"])


def macro_mean(values: np.ndarray, undefined: str = "zero") -> float:
    if undefined not in UNDEFINED_POLICIES:
        raise ValueError(f"undefined must be one of {UNDEFINED_POLICIES}")
    values = np.asarray(values, dtype=float)
    if undefined == "zero":
        values = np.where(np.isfinite(values), values, 0.0)
        return float(values.mean()) if values.size else float("nan")
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")


def prediction_metrics(frame: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Point estimates and environment metrics for yield predictions."""
    pairs = scoring_pairs(frame)
    table = _per_env_table(pairs)
    pcc = table["pcc"].to_numpy(dtype=float)
    counts = table["n"].to_numpy(dtype=float)
    mse = table["mse"].to_numpy(dtype=float)
    actual = pairs["Actual"].to_numpy()
    pred = pairs["Pred"].to_numpy()
    return {
        "env_pcc": macro_mean(pcc),
        "env_pcc_weighted": float(np.average(np.nan_to_num(pcc), weights=counts)) if counts.size else np.nan,
        "env_mse": float(mse.mean()) if counts.size else np.nan,
        "env_mse_weighted": float(np.average(mse, weights=counts)) if counts.size else np.nan,
        "global_pcc": safe_pcc(actual, pred),
        "global_mse": float(np.mean((actual - pred) ** 2)) if counts.size else np.nan,
        "n_rows": len(frame),
        "n_hybrid_env_pairs": len(pairs),
        "n_envs": len(table),
        "n_envs_with_defined_pcc": int(np.isfinite(pcc).sum()),
    }, table


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------

def env_seed_matrix(tables: Sequence[pd.DataFrame], column: str, envs: Sequence[str]) -> np.ndarray:
    """(n_envs, n_seeds) matrix of one per-env metric; NaN where a run lacks the env."""
    matrix = np.full((len(envs), len(tables)), np.nan)
    for j, table in enumerate(tables):
        matrix[:, j] = table.set_index("Env")[column].reindex(list(envs)).to_numpy(dtype=float)
    return matrix


def _fill(matrix: np.ndarray, undefined: str) -> np.ndarray:
    return np.where(np.isfinite(matrix), matrix, 0.0) if undefined == "zero" else matrix


def bootstrap_means(
    matrix: np.ndarray,
    env_draws: np.ndarray,
    rng: np.random.Generator,
    undefined: str,
) -> np.ndarray:
    """Bootstrap distribution of the seed-mean, env-mean of matrix (envs x seeds).

    env_draws is (n_boot, n_envs) of resampled environment indices; seeds are
    resampled independently for each draw.
    """
    values = _fill(matrix, undefined)
    n_boot = env_draws.shape[0]
    n_seeds = values.shape[1]
    seed_draws = rng.integers(0, n_seeds, size=(n_boot, n_seeds))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN slices -> NaN
        # (n_envs, n_boot): each env's mean over the resampled seeds of each draw
        seed_means = np.nanmean(values[:, seed_draws], axis=2)
        picked = np.take_along_axis(seed_means.T, env_draws, axis=1)  # (n_boot, n_envs)
        return np.nanmean(picked, axis=1)


def seed_mean_by_env(matrix: np.ndarray, undefined: str) -> np.ndarray:
    """Each environment's mean over seeds, after applying the undefined policy."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(_fill(matrix, undefined), axis=1)


def percentile_interval(samples: np.ndarray, level: float) -> tuple[float, float]:
    samples = samples[np.isfinite(samples)]
    if samples.size == 0:
        return float("nan"), float("nan")
    tail = (1.0 - level) / 2.0 * 100.0
    lo, hi = np.percentile(samples, [tail, 100.0 - tail])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# model summaries
# ---------------------------------------------------------------------------

@dataclass
class ModelRuns:
    """All seeds of one model, each already aligned to the same truth rows."""

    name: str
    runs: list[pd.DataFrame]
    sources: list[str]
    rank_only: bool = False

    def tables(self, subset: pd.Series | None = None) -> list[pd.DataFrame]:
        out = []
        for run in self.runs:
            frame = run if subset is None else run.loc[subset.reindex(run.index, fill_value=False).to_numpy(dtype=bool)]
            out.append(per_env_table(frame, rank_only=self.rank_only))
        return out


def summarize_model(
    model: ModelRuns,
    *,
    subset: pd.Series | None = None,
    undefined: str = "zero",
    n_boot: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[dict, pd.DataFrame]:
    tables = model.tables(subset)
    envs = sorted(set().union(*(set(t["Env"]) for t in tables)))
    if not envs:
        raise ValueError(f"{model.name}: no environments in this subset")
    pcc = env_seed_matrix(tables, "pcc", envs)
    mse = env_seed_matrix(tables, "mse", envs)
    per_seed = [macro_mean(pcc[:, j], undefined) for j in range(pcc.shape[1])]
    rng = np.random.default_rng(seed)
    env_draws = rng.integers(0, len(envs), size=(n_boot, len(envs)))
    pcc_lo, pcc_hi = percentile_interval(bootstrap_means(pcc, env_draws, rng, undefined), level)
    if model.rank_only:
        mse_point, mse_lo, mse_hi = float("nan"), float("nan"), float("nan")
    else:
        mse_point = macro_mean(seed_mean_by_env(mse, "drop"), "drop")
        mse_lo, mse_hi = percentile_interval(bootstrap_means(mse, env_draws, rng, "drop"), level)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        defined_envs = int(np.isfinite(np.nanmean(pcc, axis=1)).sum())
    summary = {
        "model": model.name,
        "n_seeds": len(tables),
        "n_rows": int(tables[0]["n"].sum()),
        "n_envs": len(envs),
        "n_envs_defined": defined_envs,
        "env_pcc": macro_mean(seed_mean_by_env(pcc, undefined), undefined),
        "env_pcc_lo": pcc_lo,
        "env_pcc_hi": pcc_hi,
        "env_pcc_seed_sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else float("nan"),
        "env_mse": mse_point,
        "env_mse_lo": mse_lo,
        "env_mse_hi": mse_hi,
        "rank_only": bool(model.rank_only),
    }
    long = []
    for j, (table, source) in enumerate(zip(tables, model.sources)):
        long.append(table.assign(model=model.name, seed_index=j, source=source))
    return summary, pd.concat(long, ignore_index=True) if long else pd.DataFrame()


def paired_difference(
    model: ModelRuns,
    reference: ModelRuns,
    *,
    subset: pd.Series | None = None,
    undefined: str = "zero",
    n_boot: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
    return_samples: bool = False,
) -> dict | tuple[dict, np.ndarray]:
    """model minus reference macro env-PCC on shared environments, with a paired interval.

    return_samples also returns the bootstrap draws of the difference, so differences from
    separate sets (folds) can be averaged draw by draw.
    """
    tables_m, tables_r = model.tables(subset), reference.tables(subset)
    envs_m = set().union(*(set(t["Env"]) for t in tables_m))
    envs_r = set().union(*(set(t["Env"]) for t in tables_r))
    envs = sorted(envs_m & envs_r)
    pm = env_seed_matrix(tables_m, "pcc", envs)
    pr = env_seed_matrix(tables_r, "pcc", envs)
    rng = np.random.default_rng(seed)
    env_draws = rng.integers(0, len(envs), size=(n_boot, len(envs)))
    diff_samples = bootstrap_means(pm, env_draws, rng, undefined) - bootstrap_means(pr, env_draws, rng, undefined)
    lo, hi = percentile_interval(diff_samples, level)
    mean_m = seed_mean_by_env(pm, undefined)
    mean_r = seed_mean_by_env(pr, undefined)
    both = np.isfinite(mean_m) & np.isfinite(mean_r)
    result = {
        "model": model.name,
        "reference": reference.name,
        "n_envs": int(both.sum()),
        "diff": macro_mean(mean_m[both], undefined) - macro_mean(mean_r[both], undefined),
        "diff_lo": lo,
        "diff_hi": hi,
        "envs_model_better": int((mean_m[both] > mean_r[both]).sum()),
        "share_boot_model_better": float(np.mean(diff_samples > 0)),
    }
    return (result, diff_samples) if return_samples else result


# ---------------------------------------------------------------------------
# truth tables and prediction alignment
# ---------------------------------------------------------------------------

def read_id_env(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=["id", "Env"])
    frame["Hybrid"] = extract_hybrid_series(frame["id"], frame["Env"], source=str(path))
    return frame


def build_truth(
    x_path: str | Path,
    y_path: str | Path,
    train_x_path: str | Path | None = None,
) -> pd.DataFrame:
    """Observed rows of one split with Env, Hybrid, parents, Actual and novelty.

    row_index is the zero-based physical row of x_path. novel_hybrid compares with
    the hybrids in train_x_path when it is given.
    """
    meta = read_id_env(x_path)
    labels = pd.read_csv(y_path)
    if "id" in labels.columns and not (labels["id"].astype(str).to_numpy() == meta["id"].astype(str).to_numpy()).all():
        raise ValueError(f"{y_path} ids are not row-aligned with {x_path}")
    meta["Actual"] = pd.to_numeric(labels["Yield_Mg_ha"], errors="coerce").to_numpy()
    meta["row_index"] = np.arange(len(meta))
    meta["parent1"], meta["parent2"] = split_hybrid_parents(meta["Hybrid"])
    meta["tester"] = meta["parent2"].astype(str)
    if train_x_path is not None:
        train_hybrids = set(read_id_env(train_x_path)["Hybrid"].astype(str))
        meta["novel_hybrid"] = ~meta["Hybrid"].astype(str).isin(train_hybrids)
    meta = meta[np.isfinite(meta["Actual"].to_numpy(dtype=float))].reset_index(drop=True)
    return meta


def _pick(columns: Iterable[str], candidates: Sequence[str]) -> str | None:
    columns = list(columns)
    return next((c for c in candidates if c in columns), None)


def align_predictions(
    truth: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    pred_column: str | None = None,
    source: str = "predictions",
    actual_tolerance: float = 1e-4,
) -> pd.DataFrame:
    """Put one prediction file onto the truth rows; Actual always comes from truth.

    Joins on row_index when the file has one (its Env must then agree), otherwise
    on (Env, Hybrid), which must be unique in truth. Every truth row needs exactly
    one prediction. If the file carries its own observed yields, they must match.
    """
    has_actual = _pick(predictions.columns, ACTUAL_COLUMN_CANDIDATES)
    if pred_column is None:
        pred_column = _pick(predictions.columns, PRED_COLUMN_CANDIDATES)
        if pred_column is None and has_actual is None and "Yield_Mg_ha" in predictions.columns:
            pred_column = "Yield_Mg_ha"  # submission format: Env, Hybrid, Yield_Mg_ha
    if pred_column is None or pred_column not in predictions.columns:
        raise ValueError(f"{source}: cannot find a prediction column (looked for {pred_column!r} "
                         f"or {PRED_COLUMN_CANDIDATES}); pass pred_column")

    if "row_index" in predictions.columns:
        keyed = predictions.drop_duplicates()
        if keyed["row_index"].duplicated().any():
            raise ValueError(f"{source}: row_index repeats with different values")
        joined = truth.merge(keyed.rename(columns={"Env": "_env_pred", "Hybrid": "_hybrid_pred"}),
                             on="row_index", how="left", suffixes=("", "_file"))
        env_ok = joined["_env_pred"].isna() | (joined["_env_pred"].astype(str) == joined["Env"].astype(str))
        if not env_ok.all():
            raise ValueError(f"{source}: Env disagrees with truth at {int((~env_ok).sum())} row_index values")
    else:
        missing_keys = {"Env", "Hybrid"} - set(predictions.columns)
        if missing_keys:
            raise ValueError(f"{source}: needs row_index or Env and Hybrid columns")
        if truth.duplicated(["Env", "Hybrid"]).any():
            raise ValueError(f"{source}: truth has repeated (Env, Hybrid); predictions need row_index")
        keep = ["Env", "Hybrid", pred_column] + ([has_actual] if has_actual else [])
        keyed = predictions[keep].drop_duplicates()
        if keyed.duplicated(["Env", "Hybrid"]).any():
            raise ValueError(f"{source}: (Env, Hybrid) repeats with different predictions")
        joined = truth.merge(keyed, on=["Env", "Hybrid"], how="left", suffixes=("", "_file"),
                             validate="one_to_one")

    pred = pd.to_numeric(joined[pred_column], errors="coerce")
    n_missing = int(pred.isna().sum())
    if n_missing:
        raise ValueError(f"{source}: {n_missing} of {len(truth)} truth rows have no finite prediction")
    file_actual = f"{has_actual}_file" if has_actual == "Actual" else has_actual
    if file_actual and file_actual in joined.columns:
        gap = np.abs(pd.to_numeric(joined[file_actual], errors="coerce") - joined["Actual"]).max()
        if not np.isfinite(gap) or gap > actual_tolerance:
            raise ValueError(f"{source}: its observed yields differ from truth by up to {gap:.4g}; "
                             "the file belongs to a different split or row order")
    out = truth.copy()
    out["Pred"] = pred.to_numpy(dtype=float)
    return out
