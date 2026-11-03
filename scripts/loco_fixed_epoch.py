#!/usr/bin/env python3
"""Score a backtest recipe at a fixed training length chosen leave-one-cohort-out.

The inner selectors (LEO, novel) share years with training and do not track the
outer cohorts, so recipes are compared at a fixed epoch instead. For each held-out
cohort, the epoch is the one with the best mean outer audit score over the *other*
cohorts (seed-mean curves); the held-out cohort is then read at that epoch. No
cohort's own curve picks its epoch, so the score is not an oracle. Ties go to the
earlier epoch.

Only epochs that every run of a recipe reached are candidates. With --reference-glob,
both recipes are restricted to the (fold, seed) runs and epochs they share, and
compared per seed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

CELLS = {"inner_val_env_pcc": "leo", "inner_novel_val_env_pcc": "novel", "outer_env_pcc": "outer"}


def load_audit_curves(checkpoints_root: str | Path, run_glob: str) -> pd.DataFrame:
    """Audit rows of every completed run (one with backtest_result.json) matching run_glob."""
    root = Path(checkpoints_root)
    rows = []
    for result_path in sorted(root.glob(f"{run_glob}/backtest/backtest_result.json")):
        result = json.loads(result_path.read_text())
        audit = pd.read_csv(result_path.parent / "outer_audit.csv").drop_duplicates("epoch", keep="last")
        rows.append(audit.assign(fold_id=result["fold_id"], seed=int(result["seed"]), run_name=result["run_name"]))
    n_incomplete = sum(1 for p in root.glob(f"{run_glob}/backtest/outer_audit.csv")
                       if not (p.parent / "backtest_result.json").exists())
    if n_incomplete:
        print(f"[WARN] skipping {n_incomplete} run(s) matching {run_glob!r} without backtest_result.json")
    if not rows:
        raise FileNotFoundError(f"no completed backtest runs match {run_glob!r} under {root}")
    curves = pd.concat(rows, ignore_index=True)
    runs = curves.drop_duplicates("run_name")
    duplicated = runs[runs.duplicated(["fold_id", "seed"], keep=False)]
    if not duplicated.empty:
        raise ValueError("glob matches more than one run per (fold, seed); narrow it:\n"
                         + duplicated[["fold_id", "seed", "run_name"]].to_string(index=False))
    return curves


def restrict_to_shared_runs(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Keep only (fold, seed) runs present in both recipes, so the comparison stays paired."""
    keys = lambda df: set(zip(df["fold_id"], df["seed"]))
    shared = keys(a) & keys(b)
    dropped = sorted((keys(a) | keys(b)) - shared)
    keep = lambda df: df[[k in shared for k in zip(df["fold_id"], df["seed"])]]
    return keep(a), keep(b), dropped


def common_epochs(curves: pd.DataFrame) -> list[int]:
    reached = [set(group["epoch"]) for _, group in curves.groupby(["fold_id", "seed"])]
    return sorted(set.intersection(*reached))


def seed_mean_curves(curves: pd.DataFrame, epochs: list[int], column: str = "outer_env_pcc") -> pd.DataFrame:
    """Rows: epochs; columns: folds; values: mean over seeds."""
    kept = curves[curves["epoch"].isin(epochs)]
    return kept.groupby(["epoch", "fold_id"])[column].mean().unstack("fold_id").sort_index()


def loco_fixed_epoch(outer: pd.DataFrame) -> pd.DataFrame:
    """Per fold: the epoch maximizing the other folds' mean curve, and the fold's score there."""
    rows = []
    for fold in outer.columns:
        epoch = int(outer.drop(columns=fold).mean(axis=1).idxmax())
        rows.append({"fold_id": fold, "loco_epoch": epoch, "outer_env_pcc": float(outer.at[epoch, fold])})
    return pd.DataFrame(rows).set_index("fold_id")


def per_seed_scores(curves: pd.DataFrame, loco: pd.DataFrame) -> pd.DataFrame:
    """Rows: seeds; columns: folds; each seed's outer score at its fold's LOCO epoch."""
    picks = loco["loco_epoch"].rename("epoch").reset_index()
    at = curves.merge(picks, on=["fold_id", "epoch"])
    return at.pivot(index="seed", columns="fold_id", values="outer_env_pcc")


def summarize(curves: pd.DataFrame, epochs: list[int], label: str) -> dict:
    outer = seed_mean_curves(curves, epochs)
    loco = loco_fixed_epoch(outer)
    seeds = per_seed_scores(curves, loco)
    cells = pd.DataFrame({name: seed_mean_curves(curves, epochs, column).mean(axis=1)
                          for column, name in CELLS.items() if column in curves})
    n_seeds = curves.groupby("fold_id")["seed"].nunique().to_dict()
    print(f"\n=== {label}: seeds per fold {n_seeds}, epochs {epochs[0]}..{epochs[-1]}")
    print("fold-mean curves (seed means, uniform over folds):")
    print(cells.to_string(float_format="%.4f"))
    print("\nLOCO fixed epoch per fold:")
    print(loco.to_string(float_format="%.4f"))
    print(f"LOCO score {loco['outer_env_pcc'].mean():.4f} (per seed: "
          + ", ".join(f"s{s} {v:.4f}" for s, v in seeds.mean(axis=1).items()) + ")")
    return {"outer": outer, "loco": loco, "seeds": seeds, "cells": cells}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints-root", default="checkpoints")
    parser.add_argument("--run-glob", required=True, help="Run directories of one recipe (one run per fold x seed).")
    parser.add_argument("--reference-glob", default=None, help="Optional reference recipe, e.g. the control.")
    parser.add_argument("--max-epoch", type=int, default=None, help="Optional cap on candidate epochs.")
    parser.add_argument("--output", default=None, help="Optional CSV of the per-fold LOCO table.")
    args = parser.parse_args(argv)

    pd.set_option("display.width", 200)
    curves = load_audit_curves(args.checkpoints_root, args.run_glob)
    reference = None
    if args.reference_glob:
        reference = load_audit_curves(args.checkpoints_root, args.reference_glob)
        curves, reference, dropped = restrict_to_shared_runs(curves, reference)
        if dropped:
            print(f"[WARN] paired comparison drops (fold, seed) runs missing from one recipe: {dropped}")
        if curves.empty:
            raise ValueError("recipe and reference share no (fold, seed) runs")
    epochs = [e for e in common_epochs(curves) if args.max_epoch is None or e <= args.max_epoch]
    if reference is not None:
        epochs = sorted(set(epochs) & set(common_epochs(reference)))
    result = summarize(curves, epochs, "recipe")
    if args.output:
        result["loco"].to_csv(args.output)
    if reference is not None:
        ref = summarize(reference, epochs, "reference")
        delta = result["loco"]["outer_env_pcc"].mean() - ref["loco"]["outer_env_pcc"].mean()
        paired = (result["seeds"].mean(axis=1) - ref["seeds"].mean(axis=1)).dropna()
        print(f"\nrecipe - reference: LOCO {delta:+.4f}; per seed "
              + ", ".join(f"s{s} {v:+.4f}" for s, v in paired.items()))
        print("fold-mean outer curve difference by epoch:")
        print((result["cells"]["outer"] - ref["cells"]["outer"]).to_string(float_format="%+.4f"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
