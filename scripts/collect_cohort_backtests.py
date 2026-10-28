#!/usr/bin/env python3
"""Collect cohort CV00 backtest results into one fold x seed table.

Reads checkpoints/*/backtest/backtest_result.json (written by train.py with
VAL_SCHEME=backtest), optionally joins the ridge reference, and summarizes the
outer_audit.csv files: how far the inner-LEO-selected checkpoint sits from the
best audited checkpoint on the outer fold (audit only; never a selector).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints-root", default="checkpoints")
    parser.add_argument("--run-glob", default="*bt-cohort_*",
                        help="Glob for run directories under --checkpoints-root (default: %(default)s).")
    parser.add_argument("--ridge", default=None, help="ridge_baseline.csv from scripts/cohort_ridge_baseline.py")
    parser.add_argument("--output", default=None, help="Optional CSV of per-run rows.")
    args = parser.parse_args(argv)

    rows = []
    for result_path in sorted(Path(args.checkpoints_root).glob(f"{args.run_glob}/backtest/backtest_result.json")):
        result = json.loads(result_path.read_text())
        row = {
            "run_name": result["run_name"],
            "fold_id": result["fold_id"],
            "seed": result["seed"],
            "checkpoint_epoch": result["checkpoint_epoch"],
            "inner_val_env_pcc": result["inner_val_env_pcc"],
            "outer_env_pcc": result["env_pcc"],
            "outer_env_pcc_weighted": result["env_pcc_weighted"],
            "n_outer_envs": result["n_envs_with_defined_pcc"],
        }
        audit_path = result_path.parent / "outer_audit.csv"
        if audit_path.exists():
            audit = pd.read_csv(audit_path)
            row["audit_best_outer_env_pcc"] = float(audit["outer_env_pcc"].max())
            row["audit_best_epoch"] = int(audit.loc[audit["outer_env_pcc"].idxmax(), "epoch"])
            row["audit_spearman_inner_vs_outer"] = float(
                audit["inner_val_env_pcc"].corr(audit["outer_env_pcc"], method="spearman")
            ) if len(audit) > 2 else float("nan")
        rows.append(row)
    if not rows:
        print("no backtest results found")
        return 1

    runs = pd.DataFrame(rows)
    if args.ridge:
        ridge = pd.read_csv(args.ridge)[["fold_id", "env_pcc"]].rename(columns={"env_pcc": "ridge_env_pcc"})
        runs = runs.merge(ridge, on="fold_id", how="left")
        runs["outer_minus_ridge"] = runs["outer_env_pcc"] - runs["ridge_env_pcc"]

    pd.set_option("display.width", 200)
    print(runs.drop(columns="run_name").sort_values(["fold_id", "seed"]).to_string(index=False, float_format="%.4f"))
    by_fold = runs.groupby("fold_id").agg(
        n=("seed", "size"), outer_mean=("outer_env_pcc", "mean"), outer_sd=("outer_env_pcc", "std"),
        inner_mean=("inner_val_env_pcc", "mean"),
    )
    if "ridge_env_pcc" in runs:
        by_fold["ridge"] = runs.groupby("fold_id")["ridge_env_pcc"].first()
    print("\nper fold:\n" + by_fold.to_string(float_format="%.4f"))
    complete = by_fold["n"].min() == by_fold["n"].max()
    print(f"\nmean over folds (uniform): outer {by_fold['outer_mean'].mean():.4f}"
          + (f", ridge {by_fold['ridge'].mean():.4f}" if "ridge" in by_fold else "")
          + ("" if complete else "  [WARNING: unequal runs per fold]"))
    if args.output:
        runs.to_csv(args.output, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
