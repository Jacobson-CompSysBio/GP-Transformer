#!/usr/bin/env python3
"""Does the transformer carry new-cross signal that ridge lacks?

For each backtest run, z-score the transformer's and ridge's outer predictions
within each environment, blend them as w * transformer + (1 - w) * ridge, and score
macro env-PCC. The pre-set headline is w = 0.5 (no tuning); the other weights are
shown for information only and must not be used to pick a blend.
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

from utils.backtest import calculate_outer_metrics  # noqa: E402

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def zscore_within_env(frame: pd.DataFrame, column: str) -> pd.Series:
    grouped = frame.groupby("Env")[column]
    return (frame[column] - grouped.transform("mean")) / grouped.transform("std").replace(0.0, np.nan)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints-root", default="checkpoints")
    parser.add_argument("--run-glob", default="*bt-cohort_*")
    parser.add_argument("--oof-name", default="outer_oof_predictions.csv",
                        help="Per-run OOF file, e.g. outer_oof_predictions_novel.csv (default: primary selector).")
    parser.add_argument("--ridge-oof", required=True, help="--oof-output of scripts/cohort_ridge_baseline.py")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    ridge = pd.read_csv(args.ridge_oof).rename(columns={"Pred": "RidgePred"})
    rows = []
    for path in sorted(Path(args.checkpoints_root).glob(f"{args.run_glob}/backtest/{args.oof_name}")):
        run = pd.read_csv(path, usecols=["row_index", "Env", "Actual", "Pred", "fold_id", "seed"])
        fold_id = run["fold_id"].iloc[0]
        joined = run.merge(ridge.loc[ridge["fold_id"] == fold_id, ["row_index", "RidgePred"]],
                           on="row_index", how="left", validate="one_to_one")
        if joined["RidgePred"].isna().any():
            raise ValueError(f"{path}: ridge OOF does not cover every outer row of {fold_id}")
        joined["z_tf"] = zscore_within_env(joined, "Pred")
        joined["z_ridge"] = zscore_within_env(joined, "RidgePred")
        row = {"fold_id": fold_id, "seed": int(run["seed"].iloc[0]), "run": path.parents[1].name}
        for w in WEIGHTS:
            blended = joined.assign(Pred=w * joined["z_tf"] + (1 - w) * joined["z_ridge"]).dropna(subset=["Pred"])
            row[f"w{w:g}"] = calculate_outer_metrics(blended)["env_pcc"]
        rows.append(row)
    if not rows:
        print("no runs found")
        return 1

    table = pd.DataFrame(rows).sort_values(["fold_id", "seed"])
    weight_cols = [f"w{w:g}" for w in WEIGHTS]
    print("macro env-PCC by transformer weight (w0 = ridge only, w1 = transformer only; w0.5 is the headline)")
    print(table.drop(columns="run").to_string(index=False, float_format="%.4f"))
    by_fold = table.groupby("fold_id")[weight_cols].mean()
    print("\nper-fold mean over seeds:\n" + by_fold.to_string(float_format="%.4f"))
    print("\nmean over folds: " + "  ".join(f"{c} {by_fold[c].mean():.4f}" for c in weight_cols))
    if args.output:
        table.to_csv(args.output, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
