#!/usr/bin/env python3
"""Check that training runs used the frozen evaluation split (no 2024 data read).

Compares each run's checkpoints/<run>/data_use.json with configs/evaluation_split_v1.json:
the LEO validation environments and row counts for its seed, the training row count, the
recipe id, a clean git tree, and that training never opened y_test.csv.

  python scripts/check_run_against_split.py checkpoints/<run_dir> [<run_dir> ...]
  python scripts/check_run_against_split.py --ckpt-files 'logs/ckpt_ids/checkpoint_dir_5935151_*.txt'
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

MANIFEST = Path("configs/evaluation_split_v1.json")


def check(run_dir: Path, frozen: dict, recipe_id: str | None) -> list[str]:
    path = run_dir / "data_use.json"
    if not path.exists():
        return [f"no data_use.json yet in {run_dir.name}"]
    record = json.loads(path.read_text())
    training = record.get("training") or {}
    # the LEO split follows validation.leo_seed (the training seed unless LEO_SEED was set)
    seed = str((training.get("validation") or {}).get("leo_seed", training.get("seed")))
    expected = frozen["leo"]["per_seed"].get(seed)
    problems = []
    if expected is None:
        problems.append(f"LEO seed {seed} is not a frozen headline seed")
    else:
        splits = training.get("splits", {})
        if splits.get("val", {}).get("envs") != expected["val_envs"]:
            problems.append("LEO validation environments differ from the frozen split")
        if splits.get("val", {}).get("n_rows") != expected["n_val_rows"]:
            problems.append(f"validation rows {splits.get('val', {}).get('n_rows')} != {expected['n_val_rows']}")
        # full-data runs also train on the LEO environments (all 2014-2023 rows)
        full_data = bool((training.get("validation") or {}).get("full_data"))
        expected_train = expected["n_train_rows"] + (expected["n_val_rows"] if full_data else 0)
        if splits.get("train", {}).get("n_rows") != expected_train:
            problems.append(f"training rows {splits.get('train', {}).get('n_rows')} != {expected_train}"
                            + (" (full data)" if full_data else ""))
    if training.get("test_labels_read_during_training") is not False:
        problems.append("training read y_test.csv")
    if record.get("git", {}).get("dirty"):
        problems.append(f"uncommitted changes: {record['git'].get('dirty_files')}")
    if recipe_id and (training.get("recipe") or {}).get("PAPER_RECIPE_ID") != recipe_id:
        problems.append(f"recipe {(training.get('recipe') or {}).get('PAPER_RECIPE_ID')} != {recipe_id}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="*", type=Path)
    parser.add_argument("--ckpt-files", help="Glob of logs/ckpt_ids/checkpoint_dir_*.txt files written by the launcher.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--recipe-id", default="paper_recipe_v1")
    args = parser.parse_args(argv)

    run_dirs = list(args.run_dirs)
    if args.ckpt_files:
        run_dirs += [Path(Path(f).read_text().strip()) for f in sorted(glob.glob(args.ckpt_files))]
    if not run_dirs:
        parser.error("give run directories or --ckpt-files")
    frozen = json.loads(args.manifest.read_text())
    failed = 0
    for run_dir in run_dirs:
        problems = check(run_dir, frozen, args.recipe_id)
        failed += bool(problems)
        print(f"{'OK  ' if not problems else 'FAIL'} {run_dir.name}" + "".join(f"\n     - {p}" for p in problems))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
