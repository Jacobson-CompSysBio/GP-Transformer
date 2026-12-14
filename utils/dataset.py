# import necessary libraries
import time, sys
import re
from pathlib import Path
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional

from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

from transformers import (
    AutoModel, 
    AutoModelForSequenceClassification, 
    AutoModelForMaskedLM, 
    AutoTokenizer
    )

from transformers.models.bert.configuration_bert import BertConfig

from .utils import *
from .backtest import load_backtest_fold_masks
from .data_integrity import extract_hybrid_series

# categorical environment columns in X_* files
ENV_CATEGORICAL_COLS = ("Irrigated", "Treatment", "Previous_Crop")
ENV_CAT_UNK = "UNK"


def normalize_env_categorical_mode(value: str) -> str:
    """
    Normalize env categorical preprocessing mode.
    - drop: legacy baseline behavior (remove categorical env fields)
    - onehot: one-hot encode categorical env fields
    """
    v = str(value).strip().lower()
    if v in {"", "false", "0", "off", "none", "no", "drop", "legacy"}:
        return "drop"
    if v in {"true", "1", "on", "yes", "onehot", "one_hot", "ohe"}:
        return "onehot"
    raise ValueError(
        f"Unsupported env_categorical_mode='{value}'. Allowed: ['drop', 'onehot']"
    )


ENV_INPUT_MODES = ("real", "zero", "shuffle")


def normalize_env_input_mode(value: str | None) -> str:
    mode = "real" if value is None or str(value).strip() == "" else str(value).strip().lower()
    if mode not in ENV_INPUT_MODES:
        raise ValueError(f"env_input_mode must be one of {ENV_INPUT_MODES} (got {value!r})")
    return mode


def apply_env_input_mode(e_scaled: np.ndarray, envs, mode: str, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Env-input ablations for the no-environment and shuffled-environment baselines.

    real     unchanged.
    zero     every feature at the training mean (0 after the training-fit scaler), so the
             model sees the same sequence with no environmental information.
    shuffle  each environment receives another environment's covariate vector: a seeded
             cyclic shift of a random order of the split's environments, so no
             environment keeps its own. Rows of one environment stay identical to each
             other. Depends only on the seed and the sorted environment names, so every
             DDP rank builds the same mapping.
    """
    mode = normalize_env_input_mode(mode)
    if mode == "real":
        return e_scaled, {"mode": "real"}
    if mode == "zero":
        return np.zeros_like(e_scaled), {"mode": "zero"}
    names = np.asarray(envs).astype(str)
    unique = np.array(sorted(set(names)))
    if len(unique) < 2:
        raise ValueError("env_input_mode='shuffle' needs at least two environments in the split")
    codes = pd.Categorical(names, categories=unique).codes
    sums = np.zeros((len(unique), e_scaled.shape[1]), dtype=np.float64)
    np.add.at(sums, codes, e_scaled)
    means = sums / np.bincount(codes, minlength=len(unique))[:, None]
    order = np.random.default_rng(int(seed)).permutation(len(unique))
    donor = np.empty(len(unique), dtype=np.int64)
    donor[order] = np.roll(order, -1)
    shuffled = means[donor[codes]].astype(e_scaled.dtype, copy=False)
    info = {
        "mode": "shuffle",
        "seed": int(seed),
        "n_envs": int(len(unique)),
        # env covariates are per environment; a nonzero value means rows got their donor's mean
        "max_within_env_deviation": float(np.abs(e_scaled - means[codes]).max()),
        "receives_covariates_of": {str(unique[i]): str(unique[donor[i]]) for i in range(len(unique))},
    }
    return shuffled, info


def _normalize_env_cat(s: pd.Series) -> pd.Series:
    """Normalize categorical env values and map missing/empty to UNK."""
    out = s.fillna(ENV_CAT_UNK).astype(str).str.strip()
    return out.replace({"": ENV_CAT_UNK, "nan": ENV_CAT_UNK, "NaN": ENV_CAT_UNK, "None": ENV_CAT_UNK})


def encode_env_categorical_features(e_block: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode known categorical environment columns while preserving numeric env features.
    Returns a float32 dataframe ready for scaling.
    """
    e_proc = e_block.copy()
    present_cats = [c for c in ENV_CATEGORICAL_COLS if c in e_proc.columns]
    for col in present_cats:
        e_proc[col] = _normalize_env_cat(e_proc[col])

    if present_cats:
        e_proc = pd.get_dummies(
            e_proc,
            columns=present_cats,
            prefix=present_cats,
            prefix_sep="=",
            dtype=np.float32,
        )

    e_proc = e_proc.apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(np.float32)
    return e_proc


def preprocess_env_features(e_block: pd.DataFrame, env_categorical_mode: str) -> pd.DataFrame:
    """
    Apply env categorical preprocessing mode and return numeric float32 env matrix.
    """
    mode = normalize_env_categorical_mode(env_categorical_mode)
    if mode == "drop":
        e_proc = e_block.drop(
            columns=[c for c in ENV_CATEGORICAL_COLS if c in e_block.columns],
            errors="ignore",
        )
        return e_proc.apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(np.float32)
    return encode_env_categorical_features(e_block)

# ----------------------------------------------------------------
# helper to get year from locations file
def _env_year_from_str(env_str: str) -> int:
    # expects strings like "DEH1_2014" -> 2014
    # robust to trailing spaces etc.
    m = re.search(r'(\d{4})$', str(env_str).strip())
    if m:
        return int(m.group(1))
    raise ValueError(f"Could not parse year from Env='{env_str}'")


def extract_hybrid_name(sample_id: str) -> str:
    """Extract hybrid name from ids formatted like '<Env>-<Parent1>/<Parent2>'."""
    sample_id = str(sample_id)
    return sample_id.split("-", 1)[1] if "-" in sample_id else sample_id


def split_hybrid_parents(hybrid: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Split hybrid names into parent1/parent2, mapping missing parent2 to empty string."""
    parts = hybrid.astype(str).str.split("/", n=1, expand=True)
    parent1 = parts[0].fillna("").astype(str).str.strip()
    if parts.shape[1] > 1:
        parent2 = parts[1].fillna("").astype(str).str.strip()
    else:
        parent2 = pd.Series("", index=hybrid.index)
    return parent1, parent2

# ----------------------------------------------------------------
# LEO (Leave-Environment-Out) validation split helper
def compute_leo_val_envs(
    x_raw: pd.DataFrame,
    test_year: int = 2024,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> set:
    """
    Compute which environments should be held out for LEO validation.
    
    Returns a set of environment names that will be used for validation.
    These environments are entirely held out from training to better
    simulate generalization to unseen environments (like the test set).
    """
    rng = np.random.default_rng(seed)
    
    # Get environments from years before test_year
    x_raw = x_raw.copy()
    x_raw['Year'] = x_raw['Env'].astype(str).apply(_env_year_from_str)
    train_val_mask = x_raw['Year'] < test_year
    
    # Get unique environments from train/val pool
    all_envs = x_raw.loc[train_val_mask, 'Env'].unique()
    n_val_envs = max(1, int(len(all_envs) * val_fraction))
    
    # Randomly select environments for validation
    val_envs = set(rng.choice(all_envs, size=n_val_envs, replace=False))
    
    return val_envs


def compute_inner_holdout_parent1s(pool: pd.DataFrame, row_fraction: float, seed: int = 1) -> set[str]:
    """Pick whole parent1 groups covering about `row_fraction` of the pool's rows.

    Grouping by parent1 keeps sibling crosses together, so held-out hybrids have
    first parents unseen in inner training, as most outer-cohort hybrids do.
    """
    rows_per_parent1 = pool['parent1'].astype(str).value_counts().sort_index()
    rng = np.random.default_rng(seed + 7919)  # decorrelated from the LEO env draw
    order = rng.permutation(len(rows_per_parent1))
    cumulative = rows_per_parent1.iloc[order].cumsum()
    n_groups = int(np.searchsorted(cumulative.to_numpy(), row_fraction * len(pool))) + 1
    return set(cumulative.index[:n_groups])


def summarize_proxy_same_tester_holdout(
    x_raw: pd.DataFrame,
    holdout_parent1s: set[str],
    proxy_tester: str,
    test_year: int = 2024,
) -> Dict[str, object]:
    """Return diagnostics for same-tester novel-cross proxy validation."""
    x = x_raw.copy()
    if "Year" not in x.columns:
        x["Year"] = x["Env"].astype(str).apply(_env_year_from_str)
    if "Hybrid" not in x.columns:
        x["Hybrid"] = extract_hybrid_series(x["id"], x["Env"], source="proxy rows")
    if "parent1" not in x.columns or "parent2" not in x.columns:
        x["parent1"], x["parent2"] = split_hybrid_parents(x["Hybrid"])

    pre_test = x[x["Year"] < test_year].copy()
    holdout = pre_test[
        (pre_test["parent2"] == proxy_tester)
        & (pre_test["parent1"].isin(holdout_parent1s))
    ].copy()
    holdout_parent1_unique = sorted(set(holdout["parent1"].astype(str)))
    other_tester_parent1s = set(
        pre_test.loc[pre_test["parent2"] != proxy_tester, "parent1"].astype(str)
    )
    other_support = sum(p in other_tester_parent1s for p in holdout_parent1_unique)

    return {
        "proxy_tester": proxy_tester,
        "proxy_row_count": int(len(holdout)),
        "proxy_hybrid_count": int(holdout["Hybrid"].nunique()) if len(holdout) else 0,
        "proxy_env_count": int(holdout["Env"].nunique()) if len(holdout) else 0,
        "proxy_parent1_count": int(len(holdout_parent1_unique)),
        "proxy_parent1_other_tester_support_frac": (
            float(other_support / len(holdout_parent1_unique))
            if holdout_parent1_unique else 0.0
        ),
        "proxy_year_counts": {
            str(int(year)): int(count)
            for year, count in holdout.groupby("Year")["id"].size().items()
        },
        "proxy_year_hybrid_counts": {
            str(int(year)): int(count)
            for year, count in holdout.groupby("Year")["Hybrid"].nunique().items()
        },
    }


def compute_proxy_same_tester_holdout(
    x_raw: pd.DataFrame,
    proxy_tester: str = "PHP02",
    holdout_frac: float = 0.20,
    seed: int = 1,
    test_year: int = 2024,
) -> tuple[set[str], Dict[str, object]]:
    """Hold out parent1 groups crossed to one tester, preserving same-tester proxy structure."""
    if not (0.0 < holdout_frac < 1.0):
        raise ValueError(f"proxy holdout fraction must be in (0, 1), got {holdout_frac}")

    x = x_raw.copy()
    if "Year" not in x.columns:
        x["Year"] = x["Env"].astype(str).apply(_env_year_from_str)
    x = x[x["Year"] < test_year].copy()
    x["Hybrid"] = extract_hybrid_series(x["id"], x["Env"], source="proxy rows")
    x["parent1"], x["parent2"] = split_hybrid_parents(x["Hybrid"])

    tester_rows = x[x["parent2"] == proxy_tester].copy()
    if tester_rows.empty:
        raise ValueError(f"No pre-{test_year} rows found for proxy tester '{proxy_tester}'")

    group_year = tester_rows.groupby("parent1")["Year"].min().sort_values(kind="stable")
    rng = np.random.default_rng(seed)
    holdout_parent1s: set[str] = set()
    for _, group in group_year.groupby(group_year):
        parent1s = group.index.to_numpy()
        n_holdout = max(1, int(round(len(parent1s) * holdout_frac)))
        picked = rng.choice(parent1s, size=min(n_holdout, len(parent1s)), replace=False)
        holdout_parent1s.update(str(p) for p in picked.tolist())

    diagnostics = summarize_proxy_same_tester_holdout(
        x_raw=x_raw,
        holdout_parent1s=holdout_parent1s,
        proxy_tester=proxy_tester,
        test_year=test_year,
    )
    diagnostics["proxy_holdout_frac"] = float(holdout_frac)
    diagnostics["proxy_seed"] = int(seed)
    diagnostics["proxy_group_years"] = {
        str(int(year)): int(count)
        for year, count in group_year.groupby(group_year).size().items()
    }
    return holdout_parent1s, diagnostics


# can use this for both rolling and non-rolling training
class GxE_Dataset(Dataset):

    def __init__(self,
                 split='train', # train <= 2022, val == 2023
                 data_path='data/maize_data_2014-2023_vs_2024_v2/', # need to go up one level and then down to data directory
                 residual: bool = False,
                 scaler: StandardScaler | None = None,
                 train_year_max: int | None = None,
                 val_year: int | None = None,
                 y_scalers: Optional[Dict[str, LabelScaler]] = None,
                 scale_targets: bool = True,
                 g_input_type: str = "tokens",
                 env_categorical_mode: str = "drop",
                 marker_stats: Optional[Dict[str, object]] = None,
                 leo_val: bool = False,
                 leo_val_envs: Optional[set] = None,
                 leo_val_fraction: float = 0.15,
                 leo_seed: int = 42,
                 leo_train_on_val_envs: bool = False,
                 val_scheme: str = "year",
                 proxy_tester: str = "PHP02",
                 proxy_holdout_frac: float = 0.20,
                 proxy_seed: int = 1,
                 proxy_val_parent1s: Optional[set[str]] = None,
                 proxy_disjoint_from_leo: bool = False,
                 backtest_assignments_path: Optional[str] = None,
                 backtest_fold_id: Optional[str] = None,
                 inner_holdout_parent1_frac: float = 0.0,
                 inner_val_parent1s: Optional[set[str]] = None,
                 inner_val_cell: str = "known",
                 inner_min_novel_hybrids_per_env: int = 10,
                 parent_vocab: Optional[Dict[str, int]] = None,
                 decomposition_path: Optional[str] = None,
                 decomposition_payload: Optional[Dict[str, object]] = None,
                 env_input_mode: str = "real",
                 env_input_seed: int = 0,
                 ):
        
        """
        Parameters:
            split (str): 'train' (2014-2022), 'val' (2023), 'test' (2024), 'sub', or
                'outer_val' (backtest outer fold; scored once after checkpoint selection)
            data_path (str): path to data directory
            residual (bool): if True, return residual targets; else return total targets
            scaler (StandardScaler|None): if None and split=='train', fit here; otherwise reuse passed scaler
            train_year_max (int|None): if not None and split=='train', filter to years <= this value
            val_year (int|None): if not None and split=='val', filter to this year
            y_scalers (Optional[Dict[str, LabelScaler]]): if not None, use these scalers for y
            scale_targets (bool): if True, scale targets using y_scalers
            g_input_type (str): "tokens" for discrete marker tokens, "grm" for GRM-standardized marker features
            env_categorical_mode (str): "drop" (legacy baseline) or "onehot" categorical env handling
            marker_stats (Optional[Dict[str, object]]): train-fitted marker stats required for val/test in g_input_type='grm'
            leo_val (bool): if True, use Leave-Environment-Out validation
            leo_val_envs (Optional[set]): pre-computed set of val environments (from train split)
            leo_val_fraction (float): fraction of environments to hold out for LEO val
            leo_seed (int): random seed for LEO environment selection
            leo_train_on_val_envs (bool): full-data training: the train split keeps the LEO
                environments, so the val split is an in-sample monitor, not a holdout. With
                val_scheme='backtest' this applies to the inner LEO environments; the outer
                fold stays held out.
            val_scheme (str): one of 'year', 'leo', 'proxy_same_tester', or 'backtest'
            proxy_tester (str): tester used for proxy_same_tester validation
            proxy_holdout_frac (float): fraction of proxy-tester parent1 groups to hold out
            proxy_seed (int): seed for proxy holdout group sampling
            proxy_val_parent1s (Optional[set[str]]): precomputed proxy held-out parent1 groups
            proxy_disjoint_from_leo (bool): if True and leo_val_envs is provided,
                exclude proxy rows from the LEO validation environments
            backtest_assignments_path (Optional[str]): CSV/CSV.GZ with fold_id,row_index,role
                (and optionally id) rows for val_scheme='backtest'; row_index is the
                zero-based physical X_train row. 'train' rows are split by inner LEO into
                train/val; 'validation' rows form the outer_val split.
            backtest_fold_id (Optional[str]): fold_id selected from the assignments file
            inner_holdout_parent1_frac (float): backtest only. If > 0, also hold out parent1
                groups covering about this fraction of outer-train rows: their rows leave inner
                training entirely, so inner validation splits into 'known' (training hybrids in
                held-out LEO envs) and 'novel' (held-out hybrids in held-out LEO envs) cells.
            inner_val_parent1s (Optional[set[str]]): precomputed held-out parent1s from train split
            inner_val_cell (str): 'known' or 'novel'; which inner cell split='val' returns
            inner_min_novel_hybrids_per_env (int): drop novel-cell envs with fewer distinct hybrids
            parent_vocab (Optional[Dict[str, int]]): train-fitted parent vocabulary, with 0 reserved for UNK
            decomposition_path (Optional[str]): JSON from fit_decomposition.py for SINN-style targets
            decomposition_payload (Optional[Dict[str, object]]): pre-loaded decomposition dict
            env_input_mode (str): 'real', 'zero' or 'shuffle' (see apply_env_input_mode)
            env_input_seed (int): seed for env_input_mode='shuffle'
        """
        super().__init__()
        self.split = split
        self.data_path = data_path
        self.residual_flag = residual
        self.leo_val = leo_val
        self.leo_train_on_val_envs = bool(leo_train_on_val_envs)
        self.val_scheme = str(val_scheme).strip().lower()
        if self.leo_val and self.val_scheme == "year":
            self.val_scheme = "leo"
        if self.val_scheme not in {"year", "leo", "proxy_same_tester", "backtest"}:
            raise ValueError(f"Unsupported val_scheme='{val_scheme}'")
        if split == "outer_val" and self.val_scheme != "backtest":
            raise ValueError("split='outer_val' requires val_scheme='backtest'")
        self.backtest_assignments_path = backtest_assignments_path
        self.backtest_fold_id = str(backtest_fold_id).strip() if backtest_fold_id is not None else None
        self.backtest_info: Optional[Dict[str, object]] = None
        self.inner_holdout_parent1_frac = float(inner_holdout_parent1_frac)
        self.inner_val_parent1s = set(inner_val_parent1s) if inner_val_parent1s is not None else None
        self.inner_val_cell = str(inner_val_cell).strip().lower()
        if self.inner_val_cell not in {"known", "novel"}:
            raise ValueError(f"inner_val_cell must be 'known' or 'novel' (got {inner_val_cell!r})")
        if not 0.0 <= self.inner_holdout_parent1_frac < 1.0:
            raise ValueError(f"inner_holdout_parent1_frac must be in [0, 1) (got {inner_holdout_parent1_frac})")
        if self.inner_val_cell == "novel" and self.inner_holdout_parent1_frac <= 0.0:
            raise ValueError("inner_val_cell='novel' requires inner_holdout_parent1_frac > 0")
        if self.val_scheme == "backtest" and split in ("train", "val", "outer_val"):
            if not self.backtest_assignments_path or not self.backtest_fold_id:
                raise ValueError(
                    "val_scheme='backtest' requires both backtest_assignments_path and backtest_fold_id"
                )
        self.proxy_tester = str(proxy_tester).strip()
        self.proxy_holdout_frac = float(proxy_holdout_frac)
        self.proxy_seed = int(proxy_seed)
        self.proxy_val_parent1s = set(proxy_val_parent1s) if proxy_val_parent1s is not None else None
        self.proxy_disjoint_from_leo = bool(proxy_disjoint_from_leo)
        self.proxy_info: Optional[Dict[str, object]] = None
        self.scale_targets = scale_targets
        self.g_input_type = str(g_input_type).strip().lower()
        self.env_categorical_mode = normalize_env_categorical_mode(env_categorical_mode)
        if self.g_input_type not in {"tokens", "grm"}:
            raise ValueError(f"g_input_type must be one of ['tokens', 'grm'] (got {g_input_type})")

        ############################################
        ### N_ENV FEATURES IN ORIGINAL DATA HERE ###
        ############################################ 
        N_ENV = 705

        ### LOAD DATA ###
        if split == 'train':
            x_path = data_path + 'X_train.csv'
            y_path = data_path + 'y_train.csv'
        elif split in ('val', 'outer_val'):
            x_path = data_path + 'X_train.csv'
            y_path = data_path + 'y_train.csv'
        elif split == 'test':
            x_path = data_path + 'X_test.csv'
            y_path = data_path + 'y_test.csv'
        else:
            raise ValueError(f"Invalid split='{split}'")
        # recorded in each run's data_use.json (utils/provenance.py)
        self.source_files = {"x": x_path, "y": y_path}

        ### READ X/Y ###
        # keep cols 'id', 'Env', stored in X_* files
        x_raw = pd.read_csv(x_path)
        y_raw = pd.read_csv(y_path)

        # drop unnamed index cols, if present
        x_raw = x_raw.loc[:, ~x_raw.columns.str.contains(r'^Unnamed')]
        y_raw = y_raw.loc[:, ~y_raw.columns.str.contains(r'^Unnamed')]

        # sanity checks
        if 'Env' not in x_raw.columns:
            raise ValueError("X_* file must contain an 'Env' column.")
        if 'id' not in x_raw.columns:
            # if 'id' used as an index upstream, recover it
            if x_raw.index.name and x_raw.index.name.lower() == 'id':
                x_raw = x_raw.reset_index().rename(columns={x_raw.columns[0]: 'id'})
            else:
                raise ValueError("X_* file must contain an 'id' column.")

        # derive Year from Env
        x_raw['Year'] = x_raw['Env'].astype(str).apply(_env_year_from_str)
        x_raw["Hybrid"] = extract_hybrid_series(x_raw["id"], x_raw["Env"], source=f"X_{split}")
        x_raw['parent1'], x_raw['parent2'] = split_hybrid_parents(x_raw['Hybrid'])
        # replicated plots share ids, so backtests key rows by physical position
        x_raw['__physical_row_index'] = np.arange(len(x_raw), dtype=np.int64)

        ### SPLIT MASK (ROLLING SETUP DEFAULTS) ###
        # LEO validation: hold out entire environments (not years)
        if self.val_scheme == "leo" and split in ("train", "val"):
            # Compute or use provided LEO val environments
            if leo_val_envs is None:
                # First call (train split) - compute the held-out environments
                leo_val_envs = compute_leo_val_envs(
                    x_raw, test_year=2024, val_fraction=leo_val_fraction, seed=leo_seed
                )
            self.leo_val_envs = leo_val_envs
            
            # Filter to years before test (2014-2023)
            pre_test_mask = x_raw['Year'] < 2024
            env_in_val = x_raw['Env'].isin(leo_val_envs)
            
            if split == "train":
                # Train: all pre-2024 data EXCEPT held-out environments (all of it for full-data runs)
                keep_mask = pre_test_mask if self.leo_train_on_val_envs else pre_test_mask & ~env_in_val
            else:  # val
                # Val: only the held-out environments (from any year < 2024)
                keep_mask = pre_test_mask & env_in_val
        elif self.val_scheme == "proxy_same_tester" and split in ("train", "val"):
            self.leo_val_envs = None
            if self.proxy_val_parent1s is None:
                holdout_parent1s, self.proxy_info = compute_proxy_same_tester_holdout(
                    x_raw,
                    proxy_tester=self.proxy_tester,
                    holdout_frac=self.proxy_holdout_frac,
                    seed=self.proxy_seed,
                    test_year=2024,
                )
                self.proxy_val_parent1s = holdout_parent1s
            else:
                self.proxy_info = summarize_proxy_same_tester_holdout(
                    x_raw=x_raw,
                    holdout_parent1s=self.proxy_val_parent1s,
                    proxy_tester=self.proxy_tester,
                    test_year=2024,
                )

            pre_test_mask = x_raw['Year'] < 2024
            in_proxy_val = (
                (x_raw['parent2'] == self.proxy_tester)
                & (x_raw['parent1'].isin(self.proxy_val_parent1s))
            )
            if self.proxy_disjoint_from_leo and leo_val_envs:
                leo_env_mask = x_raw['Env'].isin(leo_val_envs)
                removed = int((pre_test_mask & in_proxy_val & leo_env_mask).sum())
                in_proxy_val = in_proxy_val & ~leo_env_mask
                if self.proxy_info is None:
                    self.proxy_info = {}
                self.proxy_info["proxy_disjoint_from_leo"] = True
                self.proxy_info["proxy_leo_overlap_rows_removed"] = removed
                self.proxy_info["proxy_row_count_effective"] = int((pre_test_mask & in_proxy_val).sum())
            elif self.proxy_info is not None:
                self.proxy_info["proxy_disjoint_from_leo"] = False
                self.proxy_info["proxy_leo_overlap_rows_removed"] = 0
                self.proxy_info["proxy_row_count_effective"] = int((pre_test_mask & in_proxy_val).sum())
            if split == "train":
                keep_mask = pre_test_mask & ~in_proxy_val
            else:
                keep_mask = pre_test_mask & in_proxy_val
        elif self.val_scheme == "backtest" and split in ("train", "val", "outer_val"):
            backtest_masks, self.backtest_info = load_backtest_fold_masks(
                self.backtest_assignments_path,
                self.backtest_fold_id,
                n_rows=len(x_raw),
                ids=x_raw['id'],
            )
            outer_train_mask = pd.Series(backtest_masks["train"], index=x_raw.index)
            outer_validation_mask = pd.Series(backtest_masks["validation"], index=x_raw.index)
            if bool(((outer_train_mask | outer_validation_mask) & (x_raw['Year'] >= 2024)).any()):
                raise ValueError("Backtest assignments must reference historical X_train rows only")

            if split == "outer_val":
                # built only after the inner-selected checkpoint is frozen; never
                # seen by the training / early-stopping loop
                self.leo_val_envs = None
                keep_mask = outer_validation_mask
                self.backtest_info["split_role"] = "outer_validation_score_once"
            else:
                if not 0.0 < float(leo_val_fraction) < 1.0:
                    raise ValueError(
                        f"Nested backtest inner LEO requires 0 < leo_val_fraction < 1 (got {leo_val_fraction})"
                    )
                if leo_val_envs is None:
                    # inner LEO envs are drawn from the outer-train pool only
                    leo_val_envs = compute_leo_val_envs(
                        x_raw.loc[outer_train_mask], test_year=2024,
                        val_fraction=leo_val_fraction, seed=leo_seed,
                    )
                self.leo_val_envs = set(leo_val_envs)
                in_leo_env = x_raw['Env'].isin(self.leo_val_envs)
                held_parent1 = pd.Series(False, index=x_raw.index)
                if self.inner_holdout_parent1_frac > 0.0:
                    if self.leo_train_on_val_envs:
                        raise ValueError("full-data backtest training needs inner_holdout_parent1_frac=0")
                    if self.inner_val_parent1s is None:
                        self.inner_val_parent1s = compute_inner_holdout_parent1s(
                            x_raw.loc[outer_train_mask], self.inner_holdout_parent1_frac, seed=leo_seed,
                        )
                    held_parent1 = x_raw['parent1'].isin(self.inner_val_parent1s)
                inner_train_mask = outer_train_mask & ~held_parent1
                if not self.leo_train_on_val_envs:
                    inner_train_mask &= ~in_leo_env
                known_val_mask = outer_train_mask & in_leo_env & ~held_parent1
                novel_val_mask = outer_train_mask & in_leo_env & held_parent1
                if bool(novel_val_mask.any()):
                    hybrids_per_env = x_raw.loc[novel_val_mask].groupby('Env')['Hybrid'].nunique()
                    thin_envs = hybrids_per_env[hybrids_per_env < inner_min_novel_hybrids_per_env].index
                    novel_val_mask &= ~x_raw['Env'].isin(thin_envs)
                inner_val_mask = novel_val_mask if self.inner_val_cell == "novel" else known_val_mask
                if not bool(inner_train_mask.any()) or not bool(inner_val_mask.any()):
                    raise ValueError(
                        f"Nested backtest inner split produced an empty train or {self.inner_val_cell} val split"
                    )
                if bool(((inner_train_mask | inner_val_mask) & outer_validation_mask).any()):
                    raise RuntimeError("Nested backtest leakage guard: outer validation rows entered an inner split")
                if set(x_raw.loc[novel_val_mask, 'Hybrid']) & set(x_raw.loc[inner_train_mask, 'Hybrid']):
                    raise RuntimeError("Nested backtest leakage guard: novel inner hybrids appear in inner training")
                keep_mask = inner_train_mask if split == "train" else inner_val_mask
                self.backtest_info.update({
                    "split_role": "inner_train" if split == "train" else f"inner_validation_{self.inner_val_cell}",
                    "inner_leo_fraction": float(leo_val_fraction),
                    "full_data": self.leo_train_on_val_envs,
                    "inner_leo_seed": int(leo_seed),
                    "inner_val_envs": sorted(str(e) for e in self.leo_val_envs),
                    "inner_holdout_parent1_frac": self.inner_holdout_parent1_frac,
                    "n_inner_holdout_parent1s": len(self.inner_val_parent1s or ()),
                    "n_inner_train_rows": int(inner_train_mask.sum()),
                    "n_inner_known_validation_rows": int(known_val_mask.sum()),
                    "n_inner_novel_validation_rows": int(novel_val_mask.sum()),
                    "n_inner_novel_validation_envs": int(x_raw.loc[novel_val_mask, 'Env'].nunique()),
                })
        else:
            self.leo_val_envs = None
            if split == "train":
                cutoff = 2022 if train_year_max is None else train_year_max
                keep_mask = x_raw['Year'] <= cutoff
            elif split == "val":
                which = 2023 if val_year is None else val_year
                keep_mask = x_raw['Year'] == which
            else: # 'test', 'sub'
                keep_mask = x_raw['Year'] >= 2024
        
        ### FILTER/ALIGN X/Y BY MASK BUILT ON X ###
        x_filt = x_raw.loc[keep_mask.values].reset_index(drop=True)
        y_filt = y_raw.loc[keep_mask.values].reset_index(drop=True)

        # sanity check
        if len(x_filt) != len(y_filt):
            raise ValueError(f"Length mismatch after filtering: X={len(x_filt)}, Y={len(y_filt)}."
                             "Ensue X_* and y_* have identical row order.")

        # separate metadata
        self.meta = x_filt[['id', 'Env', 'Year', 'Hybrid', 'parent1', 'parent2', '__physical_row_index']].copy()
        self.meta = self.meta.rename(columns={'__physical_row_index': 'row_index'})

        ### CATEGORICAL ENV MAPPING FOR ENVWISE LOSSES ###
        # use *only* filtered envs so codes match indices
        self.env_codes = pd.Categorical(self.meta['Env'].astype(str))
        self.env_id_tensor = torch.tensor(self.env_codes.codes, dtype=torch.long)

        ### HYBRID ID MAPPING FOR CONTRASTIVE LOSSES ###
        # Extract hybrid name from id column (format: "{Env}-{Hybrid}")
        # Falls back to full id if no "-" separator is present
        hybrid_names = self.meta['Hybrid'].astype(str)
        self.hybrid_codes = pd.Categorical(hybrid_names)
        self.hybrid_id_tensor = torch.tensor(self.hybrid_codes.codes, dtype=torch.long)

        ### PARENT METADATA / OPTIONAL ABLATION TENSORS ###
        parent1_names = self.meta['parent1'].astype(str)
        parent2_names = self.meta['parent2'].astype(str)
        if parent_vocab is not None:
            self.parent_vocab = parent_vocab
        else:
            all_parents = sorted(set(parent1_names) | set(parent2_names))
            self.parent_vocab = {name: idx + 1 for idx, name in enumerate(all_parents) if name}
        p1_ids = parent1_names.map(lambda n: self.parent_vocab.get(n, 0))
        p2_ids = parent2_names.map(lambda n: self.parent_vocab.get(n, 0))
        self.parent_id_tensor = torch.stack([
            torch.tensor(p1_ids.values, dtype=torch.long),
            torch.tensor(p2_ids.values, dtype=torch.long),
        ], dim=1)

        ### BUILD FT. MATRICES ###
        # drop metadata and accidental columns. parent1/parent2 are derived into x_raw
        # above; leaving them in shifts the first env covariates into the marker block.
        feature_df = x_filt.drop(
            columns=['id', 'Env', 'Year', 'Hybrid', 'parent1', 'parent2', '__physical_row_index', 'Yield_Mg_ha'],
            errors='ignore',
        )

        # sanity
        if feature_df.shape[1] < N_ENV:
            raise ValueError(f"Feature matrix has fewer columns ({feature_df.shape[1]}) than N_ENV ({N_ENV})."
                             "Check your X_* file layout.")
        
        # genotype features (all but last N_ENV)
        g_block = feature_df.iloc[:, :-N_ENV].astype(np.float32)
        e_block = feature_df.iloc[:, -N_ENV:]

        e_block = preprocess_env_features(e_block, self.env_categorical_mode)
        # Keep val/test schema aligned with the train-fitted scaler feature order.
        if split != "train" and scaler is not None and hasattr(scaler, "feature_names_in_"):
            ref_cols = [str(c) for c in scaler.feature_names_in_.tolist()]
            e_block = e_block.reindex(columns=ref_cols, fill_value=0.0)
        elif split != "train" and scaler is not None and hasattr(scaler, "n_features_in_"):
            expected = int(scaler.n_features_in_)
            if e_block.shape[1] != expected:
                raise ValueError(
                    f"Encoded env feature dimension mismatch: got {e_block.shape[1]}, expected {expected}. "
                    "Use checkpoints/scalers that include feature_names_in for robust categorical alignment."
                )


        # store for __getitem__
        # marker inputs can be either:
        # - tokens: discrete dosages {0,1,2}
        # - grm: standardized dosage features (x - 2p) / sqrt(2p(1-p))
        g_dosage = (g_block * 2.0).astype(np.float32)  # convert from [0, 0.5, 1] -> [0, 1, 2]
        self.g_raw_dosage = g_dosage
        g_dosage_np = g_dosage.to_numpy(dtype=np.float32)
        # out-of-range dosages mean env columns leaked into the marker block; vocab=3
        # embeddings are not bounds-checked on ROCm, so fail here instead.
        if g_dosage_np.size and (g_dosage_np.min() < 0.0 or g_dosage_np.max() > 2.0):
            raise ValueError(
                f"Marker dosages must lie in [0, 2]; got min={g_dosage_np.min():.3f}, "
                f"max={g_dosage_np.max():.3f}. Check marker/env column slicing."
            )
        self.g_additive = (g_dosage_np - 1.0).astype(np.float32)
        self.g_dominance = (1.0 - np.abs(g_dosage_np - 1.0)).astype(np.float32)
        self.marker_stats = None
        if self.g_input_type == "tokens":
            self.g_data = g_dosage.round().astype('int64')
        else:
            if split == "train":
                p = np.clip(g_dosage.mean(axis=0).to_numpy(dtype=np.float32) / 2.0, 0.0, 1.0)
                scale = np.sqrt(2.0 * p * (1.0 - p)).astype(np.float32)
                valid = (scale > 1e-8).astype(np.float32)
                scale_safe = scale.copy()
                scale_safe[valid < 0.5] = 1.0
                self.marker_stats = {
                    "p": p,
                    "scale": scale_safe,
                    "valid": valid,
                    "columns": list(g_dosage.columns),
                }
            else:
                if marker_stats is None:
                    raise ValueError("For val/test/sub with g_input_type='grm', you must pass marker_stats from train.")
                p = np.asarray(marker_stats["p"], dtype=np.float32)
                scale_safe = np.asarray(marker_stats["scale"], dtype=np.float32)
                valid = np.asarray(marker_stats["valid"], dtype=np.float32)
                cols = list(marker_stats.get("columns", list(g_dosage.columns)))
                if cols != list(g_dosage.columns):
                    raise ValueError("marker_stats columns do not match current genotype columns.")
                self.marker_stats = {
                    "p": p,
                    "scale": scale_safe,
                    "valid": valid,
                    "columns": cols,
                }
            g_scaled = (g_dosage.to_numpy(dtype=np.float32) - (2.0 * p)[None, :]) / scale_safe[None, :]
            g_scaled = g_scaled * valid[None, :]
            self.g_data = pd.DataFrame(g_scaled, columns=g_dosage.columns, index=g_dosage.index)
        self.e_cols = list(e_block.columns)

        # env scaling (fit on train, reuse elsewhere)
        self.scaler = scaler if scaler is not None else StandardScaler()
        if split == 'train':
            e_scaled = self.scaler.fit_transform(e_block)
        else:
            if scaler is None:
                raise ValueError("For val/test/sub you must pass a fitted scaler.")
            e_scaled = self.scaler.transform(e_block)
        # no-env / shuffled-env ablations; the scaler above is always fit on the real features
        self.env_input_mode = normalize_env_input_mode(env_input_mode)
        e_scaled, self.env_input_info = apply_env_input_mode(
            np.asarray(e_scaled), self.meta["Env"].to_numpy(), self.env_input_mode, env_input_seed
        )
        self.e_data = pd.DataFrame(e_scaled, columns=self.e_cols, index=self.g_data.index)

        ### TARGETS / METADATA FOR OUTPUTS ###
        self.y_data = y_filt.reset_index(drop=True)

        # submission convenience
        if split == "sub":
            self.y_data = self.y_data[['Env', 'Hybrid', 'Yield_Mg_ha']]
        
        ### TARGETS: TOTAL, ENV MEAN, RESIDUAL ###
        # sanity
        if 'Yield_Mg_ha' not in self.y_data.columns:
            raise ValueError("y_* file must contain 'Yield_Mg_ha'.")
        
        total = self.y_data['Yield_Mg_ha'].astype(float)
        env_key = self.meta['Env'].astype(str).values # length = rows
        ymean = total.groupby(env_key).transform('mean')
        resid = total - ymean

        ### TARGET SCALING ###
        self.label_scalers: Dict[str, LabelScaler] = {}
        if self.scale_targets:
            if self.split == "train":
                def fit_ls(series: pd.Series) -> LabelScaler:
                    return LabelScaler(mean=float(series.mean()), std=float(series.std(ddof=0)))
                self.label_scalers['total'] = fit_ls(total)
                self.label_scalers['ymean'] = fit_ls(ymean)
                self.label_scalers['resid'] = fit_ls(resid)
            else:
                if y_scalers is None:
                    raise ValueError("For val/test/sub you must pass y_scalers.")
                self.label_scalers = y_scalers
            
            total = pd.Series(self.label_scalers['total'].transform(total.values))
            ymean = pd.Series(self.label_scalers['ymean'].transform(ymean.values))
            resid = pd.Series(self.label_scalers['resid'].transform(resid.values))

        self.total_series = total.reset_index(drop=True)
        self.env_mean = ymean.reset_index(drop=True)
        self.residual = resid.reset_index(drop=True)

        ### OPTIONAL SINN DECOMPOSITION TARGETS ###
        self.decomposition_path = decomposition_path
        self.decomposition_payload = decomposition_payload
        self.has_decomposition = False
        if (decomposition_payload is not None or decomposition_path is not None) and split not in ("sub", "test"):
            import json

            if decomposition_payload is not None:
                decomp = decomposition_payload
            else:
                with open(decomposition_path, "r") as f:
                    decomp = json.load(f)

            mu = float(decomp["mu"])
            g_lookup = decomp["G"]
            e_lookup = decomp["E"]
            year_means = {int(k): float(v) for k, v in decomp.get("year_means", {}).items()}

            env_names = self.meta["Env"].astype(str)
            hybrid_names = self.meta["Hybrid"].astype(str)
            row_years = self.meta["Year"].astype(int)
            row_mu_year = row_years.map(year_means).fillna(mu).astype(float)

            g_hat = hybrid_names.map(g_lookup).astype(float)
            e_hat = env_names.map(e_lookup).astype(float)

            n_missing_g = int(g_hat.isna().sum())
            n_missing_e = int(e_hat.isna().sum())
            if n_missing_g > 0:
                print(f"[Decomposition] {n_missing_g}/{len(g_hat)} rows have no G_hat; set to 0.0")
            if n_missing_e > 0:
                print(f"[Decomposition] {n_missing_e}/{len(e_hat)} rows have no E_hat; set to 0.0")

            self._has_g_hat = (~g_hat.isna()).reset_index(drop=True)
            self._has_e_hat = (~e_hat.isna()).reset_index(drop=True)
            g_hat = g_hat.fillna(0.0)
            e_hat = e_hat.fillna(0.0)

            raw_yield = self.y_data["Yield_Mg_ha"].astype(float)
            ge_hat = raw_yield - row_mu_year - g_hat - e_hat

            self.decomp_mu = mu
            self.decomp_year_means = year_means
            self.decomp_mu_year = row_mu_year.reset_index(drop=True)
            self.decomp_g = g_hat.reset_index(drop=True)
            self.decomp_e = e_hat.reset_index(drop=True)
            self.decomp_ge = ge_hat.reset_index(drop=True)
            self.has_decomposition = True

        # block size for tokenizers, etc.
        self.block_size = self.g_data.shape[1]
        self.n_env_fts = len(self.e_cols)
        self.n_parents = (max(self.parent_vocab.values()) + 1) if self.parent_vocab else 1

        # final sanity check 
        assert len(self.env_id_tensor) == len(self.g_data) == len(self.e_data) == len(self.y_data), \
            "Misalignment after filtering and feature/target construction"
        
    def __len__(self):
        # return length (number of rows) in dataset
        return len(self.g_data)
    
    def __getitem__(self, index: int):

        """
        Returns:
            x: {'g_data': Long[g_tokens], 'e_data': Float[env_features]}
            y:
                - for train/val: dict with 'y' (or residual pieces) and 'env_id'
                - for test/sub: dict with 'Env', 'Hybrid', 'Yield_Mg_ha'
        """
        if self.g_input_type == "tokens":
            g_tensor = torch.tensor(self.g_data.iloc[index, :].values, dtype=torch.long)
        else:
            g_tensor = torch.tensor(self.g_data.iloc[index, :].values, dtype=torch.float32)
        env_data = torch.tensor(self.e_data.iloc[index, :].values, dtype=torch.float32)
        x = {'g_data': g_tensor, 'e_data': env_data}
        if self.g_input_type == "grm":
            x["g_data_raw"] = torch.tensor(self.g_raw_dosage.iloc[index, :].values, dtype=torch.float32)
        x["parent_ids"] = self.parent_id_tensor[index]
        x["g_additive"] = torch.tensor(self.g_additive[index], dtype=torch.float32)
        x["g_dominance"] = torch.tensor(self.g_dominance[index], dtype=torch.float32)
        
        if self.split in ('sub', 'test'):
            row = self.y_data.iloc[index]
            meta = self.meta.iloc[index]
            # return columns needed for no-leak audit reporting
            keep_cols = [c for c in ('id', 'Env', 'Hybrid', 'Yield_Mg_ha') if c in self.y_data.columns]
            y = {c: row[c] for c in keep_cols}
            y.setdefault("id", meta["id"])
            y.setdefault("Env", meta["Env"])
            y.setdefault("Hybrid", meta["Hybrid"])
            y["parent1"] = meta["parent1"]
            y["parent2"] = meta["parent2"]
            return x, y

        # scaled targets if scale_targets=True or raw otherwise 
        y_total = torch.tensor([self.total_series.iloc[index]], dtype=torch.float32)
        env_id = self.env_id_tensor[index]

        hybrid_id = self.hybrid_id_tensor[index]

        if not self.residual_flag:
            y_dict = {"y": y_total, "env_id": env_id, "hybrid_id": hybrid_id}
            if self.split == "outer_val":
                y_dict["row_index"] = torch.tensor(int(self.meta["row_index"].iloc[index]), dtype=torch.long)
            if self.has_decomposition:
                y_dict["g_hat"] = torch.tensor([self.decomp_g.iloc[index]], dtype=torch.float32)
                y_dict["e_hat"] = torch.tensor([self.decomp_e.iloc[index]], dtype=torch.float32)
                y_dict["ge_hat"] = torch.tensor([self.decomp_ge.iloc[index]], dtype=torch.float32)
                y_dict["has_g_hat"] = torch.tensor([self._has_g_hat.iloc[index]], dtype=torch.bool)
                y_dict["has_e_hat"] = torch.tensor([self._has_e_hat.iloc[index]], dtype=torch.bool)
                y_dict["year_mean"] = torch.tensor([self.decomp_mu_year.iloc[index]], dtype=torch.float32)
            return x, y_dict

        # residual out
        y_env_mean = torch.tensor([self.env_mean.iloc[index]], dtype=torch.float32)
        y_residual = torch.tensor([self.residual.iloc[index]], dtype=torch.float32)
        targets = {
            'total': y_total,
            'ymean': y_env_mean,
            'resid': y_residual,
            'env_id': env_id,
            'hybrid_id': hybrid_id,
        }
        if self.has_decomposition:
            targets["g_hat"] = torch.tensor([self.decomp_g.iloc[index]], dtype=torch.float32)
            targets["e_hat"] = torch.tensor([self.decomp_e.iloc[index]], dtype=torch.float32)
            targets["ge_hat"] = torch.tensor([self.decomp_ge.iloc[index]], dtype=torch.float32)
            targets["year_mean"] = torch.tensor([self.decomp_mu_year.iloc[index]], dtype=torch.float32)
        return x, targets
