#!/usr/bin/env python3
"""Compare a run's LEO-validation curve with j4227430's, epoch by epoch. No 2024 data.

The GPU half of the frozen-recipe equivalence check (AGENTS.md item 5): the same recipe
and seed on this branch should retrace j4227430's validation curve. Two runs at one
commit agreed to 4e-6 in final PCC (manuscript replicate pair), so differences much
larger than that before calibration starts (epoch 150) mean the training loop differs.

  python scripts/compare_val_curves.py --run-id-file logs/run_ids/wandb_run_id_<job>_1.txt
  python scripts/compare_val_curves.py --history my_run_history.csv

The reference history is j4227430's wandb history (run tkrp3xxb), saved under
data/results/recipe_fingerprint/j4227430_v1/reference_wandb_tkrp3xxb/.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

METRIC = "val_loss/env_avg_pearson"
REFERENCE = "data/results/recipe_fingerprint/j4227430_v1/reference_wandb_tkrp3xxb/history.csv"


def epoch_curve(history: pd.DataFrame) -> pd.DataFrame:
    rows = history.dropna(subset=[METRIC]).copy()
    rows["epoch"] = rows["epoch"].astype(int)
    keep = [c for c in ("epoch", METRIC, "val_loss") if c in rows.columns]
    return rows[keep].drop_duplicates("epoch", keep="last").set_index("epoch").sort_index()


def fetch_wandb_history(run_id: str) -> pd.DataFrame:
    from dotenv import load_dotenv
    load_dotenv(".env")
    import wandb
    api = wandb.Api(timeout=120)
    run = api.run(f"{os.environ['WANDB_ENTITY']}/{os.environ['WANDB_PROJECT']}/{run_id}")
    return pd.DataFrame(list(run.scan_history(keys=["epoch", METRIC, "val_loss"])))


def summarize(ref: pd.DataFrame, new: pd.DataFrame, calibration_start: int) -> dict:
    shared = ref.index.intersection(new.index)
    diff = (new.loc[shared, METRIC] - ref.loc[shared, METRIC]).abs()
    pre = diff[diff.index < calibration_start]
    post = diff[diff.index >= calibration_start]

    def best(curve):
        epoch = int(curve[METRIC].idxmax())
        return {"epoch": epoch, "val_env_pcc": float(curve.loc[epoch, METRIC]), "last_epoch": int(curve.index.max())}

    return {
        "epochs_compared": int(len(shared)),
        "max_abs_diff_before_calibration": float(pre.max()) if len(pre) else None,
        "first_epoch_diff_over_1e-4": int(pre.index[pre > 1e-4][0]) if (pre > 1e-4).any() else None,
        "max_abs_diff_from_calibration_start": float(post.max()) if len(post) else None,
        "epoch0_diff": float(diff.loc[0]) if 0 in diff.index else None,
        "reference_best": best(ref),
        "run_best": best(new),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--history", type=Path, help="CSV with epoch and val_loss/env_avg_pearson columns.")
    source.add_argument("--wandb-run", help="wandb run id of the new run.")
    source.add_argument("--run-id-file", type=Path, help="logs/run_ids/wandb_run_id_<job>.txt from the launcher.")
    parser.add_argument("--reference", type=Path, default=Path(REFERENCE))
    parser.add_argument("--calibration-start", type=int, default=150)
    parser.add_argument("--bar", type=float, default=1e-3,
                        help="Pre-registered max |diff| before calibration starts for 'equivalent'.")
    parser.add_argument("--output", type=Path, help="Optional CSV of the per-epoch comparison.")
    args = parser.parse_args(argv)

    if args.history:
        new_history = pd.read_csv(args.history)
    else:
        run_id = args.wandb_run or args.run_id_file.read_text().strip()
        new_history = fetch_wandb_history(run_id)
    ref, new = epoch_curve(pd.read_csv(args.reference)), epoch_curve(new_history)
    result = summarize(ref, new, args.calibration_start)
    worst = result["max_abs_diff_before_calibration"]
    result["bar"] = args.bar
    result["equivalent"] = worst is not None and worst <= args.bar
    if args.output:
        joined = ref.join(new, lsuffix="_ref", rsuffix="_run", how="outer")
        joined.to_csv(args.output)
    print(json.dumps(result, indent=2))
    return 0 if result["equivalent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
