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
            "stop_reason": result.get("stop_reason"),
        }
        # v2 results score every inner selector's checkpoint on the same trajectory
        for name, sel in result.get("selectors", {}).items():
            row[f"outer_{name}"] = sel["env_pcc"]
            row[f"epoch_{name}"] = sel["checkpoint_epoch"]
        audit_path = result_path.parent / "outer_audit.csv"
        if audit_path.exists():
            audit = pd.read_csv(audit_path)
            row["audit_best_outer_env_pcc"] = float(audit["outer_env_pcc"].max())
            row["audit_best_epoch"] = int(audit.loc[audit["outer_env_pcc"].idxmax(), "epoch"])
            for column, label in (("inner_val_env_pcc", "leo"), ("inner_novel_val_env_pcc", "novel")):
                if column in audit and audit[column].notna().sum() > 2:
                    row[f"audit_spearman_{label}_vs_outer"] = float(
                        audit[column].corr(audit["outer_env_pcc"], method="spearman")
                    )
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
    selector_cols = [c for c in ("outer_leo", "outer_novel", "audit_best_outer_env_pcc") if c in runs]
    for column in selector_cols:
        by_fold[column] = runs.groupby("fold_id")[column].mean()
    if "ridge_env_pcc" in runs:
        by_fold["ridge"] = runs.groupby("fold_id")["ridge_env_pcc"].first()
    print("\nper fold:\n" + by_fold.to_string(float_format="%.4f"))
    complete = by_fold["n"].min() == by_fold["n"].max()
    extra = "".join(f", {c} {by_fold[c].mean():.4f}" for c in selector_cols)
    print(f"\nmean over folds (uniform): outer {by_fold['outer_mean'].mean():.4f}" + extra
          + (f", ridge {by_fold['ridge'].mean():.4f}" if "ridge" in by_fold else "")
          + ("" if complete else "  [WARNING: unequal runs per fold]"))
    if "audit_best_outer_env_pcc" in by_fold:
        print("audit_best_outer_env_pcc picks the epoch using the outer fold itself: an upper bound, not a result")
    if args.output:
        runs.to_csv(args.output, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
