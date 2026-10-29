#!/usr/bin/env python3
"""Marker-only kernel-ridge reference for backtest folds.

Fits ridge on the fold's whole train role (no inner LEO; nothing is early-stopped)
to env-centered hybrid-mean yield, predicts the validation role, and scores it
with the same macro env-PCC as train.py's outer scoring. A transformer recipe that
cannot beat this on a fold is not using transferable genetic signal there.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.backtest import calculate_outer_metrics  # noqa: E402
from utils.data_integrity import extract_hybrid_series  # noqa: E402

N_ENV = 705  # trailing env columns in X_*; matches utils/dataset.py


def load_hybrid_markers(x_train: Path, chunksize: int = 10_000):
    header = pd.read_csv(x_train, nrows=0).columns.tolist()
    marker_cols = header[2:-N_ENV]
    meta, genotypes = [], {}
    for chunk in pd.read_csv(x_train, usecols=["id", "Env", *marker_cols], chunksize=chunksize):
        chunk["Hybrid"] = extract_hybrid_series(chunk["id"], chunk["Env"], source=str(x_train))
        meta.append(chunk[["Env", "Hybrid"]])
        first = chunk.drop_duplicates("Hybrid")
        for hybrid, row in zip(first["Hybrid"], first[marker_cols].to_numpy(dtype=np.float32)):
            genotypes.setdefault(hybrid, row)
    meta = pd.concat(meta, ignore_index=True)
    names = pd.Index(sorted(genotypes))
    G = np.stack([genotypes[h] for h in names]).astype(np.float64)
    G -= G.mean(axis=0)
    return meta, names, G


def ridge_predict(G, names, train_hybrids, train_target, predict_hybrids, lam):
    Xtr = G[names.get_indexer(train_hybrids)]
    K = Xtr @ Xtr.T
    alpha = np.linalg.solve(K + lam * np.trace(K) / len(K) * np.eye(len(K)), train_target - train_target.mean())
    return G[names.get_indexer(predict_hybrids)] @ (Xtr.T @ alpha) + train_target.mean()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/maize_data_2014-2023_vs_2024_v2")
    parser.add_argument("--assignments", required=True)
    parser.add_argument("--lam", type=float, default=1.0, help="Ridge penalty relative to mean kernel diagonal.")
    parser.add_argument("--output", required=True, help="CSV of per-fold ridge metrics.")
    parser.add_argument("--oof-output", default=None,
                        help="Optional CSV.GZ of per-row validation predictions (fold_id,row_index,Env,Pred).")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    meta, names, G = load_hybrid_markers(data_dir / "X_train.csv")
    meta["Yield_Mg_ha"] = pd.read_csv(data_dir / "y_train.csv")["Yield_Mg_ha"].to_numpy()
    if meta["Yield_Mg_ha"].isna().any():
        raise ValueError("y_train contains missing yields")
    meta["yc"] = meta["Yield_Mg_ha"] - meta.groupby("Env")["Yield_Mg_ha"].transform("mean")

    assignments = pd.read_csv(args.assignments)
    rows, oof = [], []
    for fold_id, fold in assignments.groupby("fold_id", sort=False):
        train = meta.iloc[fold.loc[fold["role"] == "train", "row_index"].to_numpy()]
        val_index = fold.loc[fold["role"] == "validation", "row_index"].to_numpy()
        val = meta.iloc[val_index].copy()
        val["row_index"] = val_index
        hybrid_means = train.groupby("Hybrid")["yc"].mean()
        val_hybrids = val["Hybrid"].unique()
        pred = ridge_predict(G, names, hybrid_means.index, hybrid_means.to_numpy(), val_hybrids, args.lam)
        val["Pred"] = val["Hybrid"].map(pd.Series(pred, index=val_hybrids))
        val["Actual"] = val["Yield_Mg_ha"]
        metrics = calculate_outer_metrics(val)
        rows.append({"fold_id": fold_id, "model": "ridge_g_only", "lam": args.lam, **metrics})
        oof.append(val[["row_index", "Env", "Pred"]].assign(fold_id=fold_id))
        print(f"{fold_id}: ridge env_pcc {metrics['env_pcc']:.4f} ({metrics['n_envs_with_defined_pcc']} envs)")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    if args.oof_output:
        pd.concat(oof).to_csv(args.oof_output, index=False)
    print(json.dumps({"wrote": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
