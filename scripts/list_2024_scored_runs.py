#!/usr/bin/env python3
"""List every wandb run in the project that logged a 2024 test score (read-only).

This is the evidence for row 2 of the 2024-label ledger in docs/EVALUATION_SPLIT.md: how
many runs were scored on 2024 during development, when, and with what results.

  python scripts/list_2024_scored_runs.py \\
      --output data/results/evaluation_split_v1/wandb_runs_with_2024_scores.csv

Needs WANDB_ENTITY, WANDB_PROJECT and WANDB_API_KEY in .env, and network access (on
Frontier, set https_proxy=http://proxy.ccs.ornl.gov:3128).
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    from dotenv import load_dotenv
    load_dotenv(".env")
    import wandb

    api = wandb.Api(timeout=120)
    path = f"{os.environ['WANDB_ENTITY']}/{os.environ['WANDB_PROJECT']}"
    n_runs, rows = 0, []
    for run in api.runs(path, per_page=500):
        n_runs += 1
        summary = run.summary._json_dict
        pcc = summary.get("test/env_avg_pearson", summary.get("test/rank_env_pcc"))
        if pcc is None:
            continue
        rows.append({"id": run.id, "name": run.name, "created": run.created_at, "state": run.state,
                     "group": run.group, "test_env_pcc": pcc, "test_env_mse": summary.get("test/env_avg_mse")})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "name", "created", "state", "group",
                                                    "test_env_pcc", "test_env_mse"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"runs in {path}: {n_runs} | runs with a 2024 test score: {len(rows)} -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
