#!/usr/bin/env python3
"""Reference predictors every model in the paper is compared with. No training.

Each set has training rows (with yields) and held-out rows. For 2024 the training
rows are all of X_train (2014-2023) and the held-out rows are the observed X_test
rows; for a fold (scripts/build_forward_folds.py) they are the fold's 'train' and
'validation' roles.

  grand_mean       training mean yield. MSE reference; within-env r is undefined.
  site_mean        mean training yield at the same site (Env without its year), else
                   the grand mean. A realistic environment-mean predictor for MSE.
  oracle_env_mean  the held-out environment's own mean yield. Uses held-out labels:
                   the MSE floor for any model with no within-environment signal.
  tester_mean      site_mean + the tester's mean env-centered training yield (0 for an
                   unseen tester). Within-env r is the tester-identity signal.
  het_only         site_mean + a one-slope fit of env-centered yield on genome-wide
                   heterozygosity (share of heterozygous markers).
  ridge            site_mean + additive marker ridge (kernel form) on env-centered
                   hybrid means, lambda 1 x the mean kernel diagonal.
  ridge_het        within-env z(ridge) + z(het), untuned. Rank-only, so no MSE.
                   Heterozygosity alone scores 0.243 on 2024 new hybrids, so a model
                   claim needs to beat this, not ridge.

Ridge centering matters on 2024. Markers are centered on the set's training
hybrids by default (--center train). Centering over every genotyped hybrid instead
(--center all) uses no labels either, but moves 2024 ridge from 0.205 to 0.052
(new hybrids 0.056 -> -0.069),
because 2024's new hybrids shift the marker means. Report the convention with
the number.

Writes, per set, one prediction file per baseline (row_index, Env, Hybrid, Actual,
Pred, plus fold_id for folds) that scripts/score_predictions.py can read, and
scores.csv from utils/scoring.py. Reading 2024 yields here is reporting, not
model selection.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.data_integrity import extract_hybrid_series, split_hybrid_parents  # noqa: E402
from utils.provenance import file_record, git_state, invocation, utc_now, write_json  # noqa: E402
from utils.scoring import UNDEFINED_POLICIES, ModelRuns, summarize_model  # noqa: E402

BASELINES = {
    "grand_mean": {"uses_heldout_labels": False, "rank_only": False},
    "site_mean": {"uses_heldout_labels": False, "rank_only": False},
    "oracle_env_mean": {"uses_heldout_labels": True, "rank_only": False},
    "tester_mean": {"uses_heldout_labels": False, "rank_only": False},
    "het_only": {"uses_heldout_labels": False, "rank_only": False},
    "ridge": {"uses_heldout_labels": False, "rank_only": False},
    "ridge_het": {"uses_heldout_labels": False, "rank_only": True},
}
DEFAULT_FOLD_SETS = {"forward_panel": "data/results/forward_panel_cv/v1/assignments.csv.gz"}
N_ENV = 705  # trailing env columns in X_*; matches utils/dataset.py


def read_features(path: Path, marker_cols: list[str], chunksize: int = 5000):
    """Per-row heterozygosity and mean dosage, plus one marker row per hybrid."""
    rows, genotypes = [], {}
    for chunk in pd.read_csv(path, usecols=["id", "Env", *marker_cols], chunksize=chunksize):
        markers = chunk[marker_cols].to_numpy(dtype=np.float32)
        if markers.max() > 1.0 or markers.min() < 0.0:
            raise ValueError(f"{path}: expected marker values in [0, 1]")
        hybrid = extract_hybrid_series(chunk["id"], chunk["Env"], source=str(path))
        rows.append(pd.DataFrame({
            "Env": chunk["Env"].to_numpy(), "Hybrid": hybrid.to_numpy(),
            "het": (4 * markers * (1 - markers)).mean(axis=1), "dosage": markers.mean(axis=1),
        }))
        for name, row in zip(hybrid.to_numpy(), markers):
            genotypes.setdefault(name, row)
    return pd.concat(rows, ignore_index=True), genotypes


def zscore_within_env(frame: pd.DataFrame, column: str) -> pd.Series:
    grouped = frame.groupby("Env")[column]
    return (frame[column] - grouped.transform("mean")) / grouped.transform("std").replace(0.0, np.nan)


def ridge_predict(G, names, train_hybrids, train_target, predict_hybrids, lam):
    """Kernel ridge on markers; lam is relative to the mean kernel diagonal."""
    Xtr = G[names.get_indexer(train_hybrids)]
    K = Xtr @ Xtr.T
    alpha = np.linalg.solve(K + lam * np.trace(K) / len(K) * np.eye(len(K)), train_target - train_target.mean())
    return G[names.get_indexer(predict_hybrids)] @ (Xtr.T @ alpha) + train_target.mean()


def site_of(envs: pd.Series) -> pd.Series:
    return envs.astype(str).str.replace(r"_\d{4}$", "", regex=True)


def predict_baselines(train: pd.DataFrame, held: pd.DataFrame, G: np.ndarray, names: pd.Index,
                      lam: float = 1.0, center: str = "train") -> dict[str, np.ndarray]:
    """Every baseline's prediction for the held-out rows.

    train needs Env, Hybrid, tester, het, y; held needs Env, Hybrid, tester, het, and y
    only for the oracle. G is the uncentered marker matrix (rows = names); center
    picks the hybrids whose mean is subtracted before ridge: 'train' (this set's
    training hybrids) or 'all' (every row of G).
    """
    if center == "train":
        G = G - G[names.get_indexer(train["Hybrid"].unique())].mean(axis=0)
    elif center == "all":
        G = G - G.mean(axis=0)
    else:
        raise ValueError("center must be 'train' or 'all'")
    grand = float(train["y"].mean())
    yc = train["y"] - train.groupby("Env")["y"].transform("mean")

    site_means = train.groupby(site_of(train["Env"]))["y"].mean()
    site = site_of(held["Env"]).map(site_means).fillna(grand).to_numpy(dtype=float)

    tester_effect = yc.groupby(train["tester"]).mean()
    tester = held["tester"].map(tester_effect).fillna(0.0).to_numpy(dtype=float)

    slope, intercept = np.polyfit(train["het"].to_numpy(dtype=float), yc.to_numpy(dtype=float), 1)
    het = intercept + slope * held["het"].to_numpy(dtype=float)

    hybrid_means = yc.groupby(train["Hybrid"]).mean()
    held_hybrids = held["Hybrid"].unique()
    ridge_hybrid = ridge_predict(G, names, hybrid_means.index, hybrid_means.to_numpy(), held_hybrids, lam)
    ridge = held["Hybrid"].map(pd.Series(ridge_hybrid, index=held_hybrids)).to_numpy(dtype=float)

    scored = held[["Env"]].assign(ridge=ridge, het=held["het"].to_numpy(dtype=float))
    ridge_het = (zscore_within_env(scored, "ridge") + zscore_within_env(scored, "het")).fillna(0.0)

    return {
        "grand_mean": np.full(len(held), grand),
        "site_mean": site,
        "oracle_env_mean": held.groupby("Env")["y"].transform("mean").to_numpy(dtype=float),
        "tester_mean": site + tester,
        "het_only": site + het,
        "ridge": site + ridge,
        "ridge_het": ridge_het.to_numpy(dtype=float),
    }


def genotype_matrix(*genotype_maps: dict[str, np.ndarray]) -> tuple[pd.Index, np.ndarray]:
    """Uncentered marker matrix over every hybrid in the maps (earlier maps win)."""
    merged: dict[str, np.ndarray] = {}
    for genotypes in genotype_maps:
        for hybrid, row in genotypes.items():
            merged.setdefault(hybrid, row)
    names = pd.Index(sorted(merged))
    return names, np.stack([merged[h] for h in names]).astype(np.float64)


def load_rows(data_dir: Path, split: str, marker_cols: list[str]):
    rows, genotypes = read_features(data_dir / f"X_{split}.csv", marker_cols)
    rows["y"] = pd.read_csv(data_dir / f"y_{split}.csv")["Yield_Mg_ha"].to_numpy()
    rows["row_index"] = np.arange(len(rows))
    rows["tester"] = split_hybrid_parents(rows["Hybrid"])[1].astype(str)
    return rows, genotypes


def prediction_frame(held: pd.DataFrame, pred: np.ndarray, fold_id: str | None) -> pd.DataFrame:
    frame = held[["row_index", "Env", "Hybrid"]].copy()
    frame["Actual"] = held["y"].to_numpy(dtype=float)
    frame["Pred"] = pred
    if fold_id is not None:
        frame.insert(0, "fold_id", fold_id)
    return frame


def score_set(set_name: str, fold_id: str | None, held: pd.DataFrame, preds: dict[str, np.ndarray],
              subsets: dict[str, pd.Series | None], scoring: dict) -> list[dict]:
    rows = []
    for name, pred in preds.items():
        run = prediction_frame(held, pred, None).reset_index(drop=True)
        model = ModelRuns(name=name, runs=[run], sources=[set_name], rank_only=BASELINES[name]["rank_only"])
        for subset, mask in subsets.items():
            summary, _ = summarize_model(model, subset=None if mask is None else mask.reset_index(drop=True),
                                         **scoring)
            rows.append({"set": set_name, "fold_id": fold_id, "subset": subset, **summary,
                         "uses_heldout_labels": BASELINES[name]["uses_heldout_labels"]})
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/maize_data_2014-2023_vs_2024_v2")
    parser.add_argument("--output-dir", default="data/results/reference_baselines/v1")
    parser.add_argument("--fold-set", action="append", metavar="NAME=ASSIGNMENTS",
                        help="Fold set to score (default: the year-ahead folds, forward_panel).")
    parser.add_argument("--skip-2024", action="store_true")
    parser.add_argument("--skip-folds", action="store_true")
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--center", choices=("train", "all"), default="train",
                        help="Hybrids whose marker mean is subtracted before ridge (see above).")
    parser.add_argument("--undefined", choices=UNDEFINED_POLICIES, default="zero")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    data_dir, out = Path(args.data_dir), Path(args.output_dir)
    scoring = dict(undefined=args.undefined, n_boot=args.n_boot, seed=args.seed)
    fold_sets = DEFAULT_FOLD_SETS if not args.fold_set else dict(item.split("=", 1) for item in args.fold_set)

    marker_cols = pd.read_csv(data_dir / "X_train.csv", nrows=0).columns.tolist()[2:-N_ENV]
    train, train_g = load_rows(data_dir, "train", marker_cols)
    print(f"[INFO] read {len(train):,} training rows, {len(marker_cols):,} markers", flush=True)

    all_scores: list[dict] = []
    inputs = {"X_train": file_record(data_dir / "X_train.csv", hash_contents=False),
              "y_train": file_record(data_dir / "y_train.csv")}

    if not args.skip_2024:
        test, test_g = load_rows(data_dir, "test", marker_cols)
        test = test[np.isfinite(test["y"].to_numpy(dtype=float))]
        names, G = genotype_matrix(train_g, test_g)
        preds = predict_baselines(train, test, G, names, args.lam, args.center)
        novel = ~test["Hybrid"].isin(set(train["Hybrid"]))
        target = out / "2024"
        target.mkdir(parents=True, exist_ok=True)
        for name, pred in preds.items():
            prediction_frame(test, pred, None).to_csv(target / f"{name}.csv.gz", index=False)
        all_scores += score_set("2024", None, test, preds, {"all": None, "new": novel, "known": ~novel}, scoring)
        inputs.update({"X_test": file_record(data_dir / "X_test.csv"), "y_test": file_record(data_dir / "y_test.csv")})
        print(f"[INFO] scored 2024: {len(test):,} rows, {test['Env'].nunique()} envs", flush=True)

    if not args.skip_folds:
        names, G = genotype_matrix(train_g)
        for set_name, assignments_path in fold_sets.items():
            assignments = pd.read_csv(assignments_path)
            inputs[f"assignments:{set_name}"] = file_record(assignments_path)
            frames = {name: [] for name in BASELINES}
            for fold_id, fold in assignments.groupby("fold_id", sort=False):
                fold_train = train.iloc[fold.loc[fold["role"] == "train", "row_index"].to_numpy()]
                fold_held = train.iloc[fold.loc[fold["role"] == "validation", "row_index"].to_numpy()]
                preds = predict_baselines(fold_train, fold_held, G, names, args.lam, args.center)
                for name, pred in preds.items():
                    frames[name].append(prediction_frame(fold_held, pred, str(fold_id)))
                # folds that hold out both new and known hybrids are also scored by subset, as 2024 is
                novel = ~fold_held["Hybrid"].isin(set(fold_train["Hybrid"]))
                subsets = {"all": None}
                if novel.any() and (~novel).any():
                    subsets.update({"new": novel, "known": ~novel})
                all_scores += score_set(set_name, str(fold_id), fold_held, preds, subsets, scoring)
                print(f"[INFO] scored {set_name}/{fold_id}: {len(fold_held):,} rows", flush=True)
            target = out / set_name
            target.mkdir(parents=True, exist_ok=True)
            for name, parts in frames.items():
                pd.concat(parts, ignore_index=True).to_csv(target / f"{name}.csv.gz", index=False)

    scores = pd.DataFrame(all_scores)
    fold_means = (scores[scores["fold_id"].notna()]
                  .groupby(["set", "subset", "model"], sort=False)[["env_pcc", "env_mse"]].mean()
                  .reset_index().assign(fold_id="fold_mean"))
    scores = pd.concat([scores, fold_means], ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "scores.csv", index=False)
    write_json(out / "manifest.json", {
        "created_utc": utc_now(), "git": git_state(), "invocation": invocation(),
        "settings": {**scoring, "lam": args.lam, "center": args.center, "fold_sets": fold_sets},
        "baselines": BASELINES, "inputs": inputs,
    })

    pd.set_option("display.width", 220)
    view = scores[(scores["fold_id"].isna()) | (scores["fold_id"] == "fold_mean")]
    print("\n" + view[["set", "fold_id", "subset", "model", "n_envs_defined", "env_pcc", "env_pcc_lo",
                       "env_pcc_hi", "env_mse"]].to_string(index=False, float_format="%.3f"))
    print(f"\n[INFO] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
