#!/usr/bin/env python3
"""Build two-year-cohort CV00 (new genotype x new year) backtest folds.

For each held-out cohort (e.g. 2018-2019):

  train      = every pre-2024 row outside the cohort (earlier AND later years)
  validation = cohort rows whose hybrid never appears in train, restricted to
               environments with >= --min-hybrids-per-env distinct such hybrids
  (excluded) = remaining cohort rows: known hybrids and ineligible environments.
               They are in neither role, so held-out environments never leak
               into training.

--min-tester-train-rows N keeps only validation hybrids whose tester (parent2) has
at least N train rows, so the held-out cross is a new parent1 x a known tester, as
in the 2024 test. Two-year cohorts usually hide the tester (testers run ~2 years);
single-year folds (e.g. --cohorts 2019-2019) keep it known. Single-year folds are
named year_YYYY.

Parental relatives stay available: only the exact cross must be unseen. Inner
LEO for checkpoint selection is drawn later, inside train.py, from the train role.

Output (consumed by GxE_Dataset(val_scheme="backtest")):
  assignments.csv.gz  fold_id,row_index,role,id   (row_index = physical X_train row)
  folds.csv           one summary row per fold
  manifest.json       inputs, parameters, and an X_train identity digest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.data_integrity import extract_hybrid_series, split_hybrid_parents  # noqa: E402

DEFAULT_COHORTS = "2014-2015,2016-2017,2018-2019,2020-2021,2022-2023"


def parse_cohorts(spec: str) -> list[tuple[int, ...]]:
    cohorts = []
    for block in spec.split(","):
        start, end = (int(y) for y in block.strip().split("-"))
        if end < start:
            raise ValueError(f"Cohort {block!r} ends before it starts")
        cohorts.append(tuple(range(start, end + 1)))
    flat = [y for c in cohorts for y in c]
    if len(flat) != len(set(flat)):
        raise ValueError(f"Cohorts overlap: {spec!r}")
    return cohorts


def load_row_metadata(x_train: Path) -> pd.DataFrame:
    meta = pd.read_csv(x_train, usecols=["id", "Env"])
    meta["row_index"] = range(len(meta))
    meta["Year"] = meta["Env"].astype(str).str.extract(r"(\d{4})$")[0].astype(int)
    meta["Hybrid"] = extract_hybrid_series(meta["id"], meta["Env"], source=str(x_train))
    meta["parent1"], meta["parent2"] = split_hybrid_parents(meta["Hybrid"], strict=False)
    return meta


def build_fold(meta: pd.DataFrame, cohort: tuple[int, ...], min_hybrids_per_env: int,
               min_tester_train_rows: int = 0):
    fold_id = f"year_{cohort[0]}" if len(cohort) == 1 else f"cohort_{cohort[0]}_{cohort[-1]}"
    historical = meta["Year"] < 2024
    in_cohort = meta["Year"].isin(cohort)
    train = meta[historical & ~in_cohort]
    new_hybrids = meta[in_cohort & ~meta["Hybrid"].isin(set(train["Hybrid"]))]
    tester_train_rows = new_hybrids["parent2"].map(train["parent2"].value_counts()).fillna(0)
    candidates = new_hybrids[tester_train_rows >= min_tester_train_rows]
    hybrids_per_env = candidates.groupby("Env")["Hybrid"].nunique()
    eligible_envs = set(hybrids_per_env[hybrids_per_env >= min_hybrids_per_env].index)
    validation = candidates[candidates["Env"].isin(eligible_envs)]

    seen_parents = set(train["parent1"]) | set(train["parent2"])
    assignments = pd.concat([
        train[["row_index", "id"]].assign(role="train"),
        validation[["row_index", "id"]].assign(role="validation"),
    ]).assign(fold_id=fold_id)[["fold_id", "row_index", "role", "id"]]
    summary = {
        "fold_id": fold_id,
        "cohort_years": "-".join(str(y) for y in (cohort[0], cohort[-1])),
        "n_train_rows": len(train),
        "n_train_envs": train["Env"].nunique(),
        "n_train_hybrids": train["Hybrid"].nunique(),
        "n_validation_rows": len(validation),
        "n_validation_envs": validation["Env"].nunique(),
        "n_validation_hybrids": validation["Hybrid"].nunique(),
        "n_excluded_cohort_rows": int(in_cohort.sum()) - len(validation),
        "n_envs_dropped_below_min_hybrids": len(hybrids_per_env) - len(eligible_envs),
        "n_new_hybrid_rows_dropped_for_tester": len(new_hybrids) - len(candidates),
        "validation_median_tester_train_rows": float(
            validation["parent2"].map(train["parent2"].value_counts()).fillna(0).median()
        ) if len(validation) else 0.0,
        "validation_parent1_seen_frac": float(validation["parent1"].isin(seen_parents).mean()),
        "validation_parent2_seen_frac": float(validation["parent2"].isin(seen_parents).mean()),
        "validation_tester_row_frac": json.dumps(
            validation["parent2"].value_counts(normalize=True).head(5).round(3).to_dict()
        ),
        "min_hybrids_per_env": min_hybrids_per_env,
        "min_tester_train_rows": min_tester_train_rows,
    }
    return assignments, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/maize_data_2014-2023_vs_2024_v2",
                        help="Directory with the X_train.csv that training will read.")
    parser.add_argument("--cohorts", default=DEFAULT_COHORTS,
                        help="Comma-separated, non-overlapping year blocks (default: %(default)s).")
    parser.add_argument("--min-hybrids-per-env", type=int, default=20,
                        help="Drop validation envs with fewer distinct unseen hybrids (default: %(default)s).")
    parser.add_argument("--min-tester-train-rows", type=int, default=0,
                        help="Keep only validation hybrids whose tester has this many train rows (default: off).")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    x_train = Path(args.data_dir) / "X_train.csv"
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    meta = load_row_metadata(x_train)
    parts, summaries = [], []
    for cohort in parse_cohorts(args.cohorts):
        assignments, summary = build_fold(meta, cohort, args.min_hybrids_per_env, args.min_tester_train_rows)
        parts.append(assignments)
        summaries.append(summary)
        print(f"{summary['fold_id']}: train {summary['n_train_rows']:,} rows | validation "
              f"{summary['n_validation_rows']:,} rows, {summary['n_validation_envs']} envs, "
              f"{summary['n_validation_hybrids']:,} hybrids")

    pd.concat(parts).to_csv(out / "assignments.csv.gz", index=False)
    pd.DataFrame(summaries).to_csv(out / "folds.csv", index=False)
    identity = hashlib.sha256(
        meta[["id", "Env"]].to_csv(index=False, lineterminator="\n").encode("utf-8")
    ).hexdigest()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    manifest = {
        "schema_version": "cohort-cv00-folds/v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "x_train": str(x_train.resolve()),
        "x_train_n_rows": len(meta),
        "x_train_id_env_sha256": identity,
        "cohorts": args.cohorts,
        "min_hybrids_per_env": args.min_hybrids_per_env,
        "min_tester_train_rows": args.min_tester_train_rows,
        "folds": [s["fold_id"] for s in summaries],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out}/assignments.csv.gz, folds.csv, manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
