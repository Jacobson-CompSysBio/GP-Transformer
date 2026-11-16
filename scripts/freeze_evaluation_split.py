#!/usr/bin/env python3
"""Freeze, or verify, the Chapter 3 evaluation split.

Writes configs/evaluation_split_v1.json: the exact data every paper number rests on.

  data            sha256 and row/env counts of the four v2 files
  training/LEO    for each headline seed, the LEO validation environments and the
                  training/validation row and environment counts. Training never
                  opens y_test.csv.
  benchmark_2024  the 9,486 scored rows (22 environments) and their composition. They
                  equal the organizers' released observations exactly; the 571
                  template rows without a released yield are listed by environment.
  folds           sha256 and per-fold counts of the CV assignment files used for the
                  limits analysis
  protocol        checkpoint selection, model comparison and final reporting rules

  python scripts/freeze_evaluation_split.py              # write the manifest
  python scripts/freeze_evaluation_split.py --verify     # re-derive and compare

The human-readable account, including every use of the 2024 labels, is
docs/EVALUATION_SPLIT.md. --verify reads y_test.csv only to hash it and to count rows.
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

from utils.data_integrity import extract_hybrid_series, split_hybrid_parents  # noqa: E402
from utils.dataset import compute_leo_val_envs  # noqa: E402
from utils.provenance import git_state, sha256_file, utc_now  # noqa: E402

DATA_DIR = Path("data/maize_data_2014-2023_vs_2024_v2")
RAW_TEST = Path("data/Testing_data")
MANIFEST = Path("configs/evaluation_split_v1.json")
HEADLINE_SEEDS = (1, 2, 3, 4, 5)
LEO_VAL_FRACTION = 0.15
FOLD_SETS = {
    "cohort_cv00": Path("data/results/cohort_cv00/v1/assignments.csv.gz"),
    "known_tester_cv00": Path("data/results/known_tester_cv00/v1/assignments.csv.gz"),
}

PROTOCOL = {
    "training": ("All 2014-2023 rows of X_train/y_train except the seed's LEO validation environments. "
                 "Env features are standardized with a scaler fit on the training rows only. "
                 "The 2024 features (markers, env covariates) are model inputs at prediction time only."),
    "validation": ("Leave-environment-out: 15% of the 238 pre-2024 environments (35), drawn by "
                   "utils.dataset.compute_leo_val_envs with seed = run seed, held out of fitting entirely."),
    "checkpoint_selection": ("best_leo.pt = the epoch with the highest LEO macro env-PCC of the rank prediction "
                             "(eps 1e-8), ties broken by lower validation loss; early stop after 200 epochs "
                             "without improvement; at most 3000 epochs. No 2024 data."),
    "model_comparison": ("From the freeze on, no recipe, hyperparameter, epoch or ensemble weight is chosen on 2024. "
                         "Comparisons that inform choices use the LEO validation split or the CV folds below. "
                         "Comparisons on 2024 are reported, never used to choose."),
    "final_reporting": ("2024 macro env-PCC and env-MSE on the 9,486 benchmark rows (22 environments), by "
                        "scripts/score_predictions.py: undefined environments score r = 0, environment x seed "
                        "bootstrap (10,000 draws, 95%), subsets all / new hybrids / known hybrids, paired "
                        "differences against the reference baselines. Headline = paper_recipe_v1, seeds 1-5, "
                        "scored once."),
}


def read_id_env(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=["id", "Env"])
    frame["Hybrid"] = extract_hybrid_series(frame["id"], frame["Env"], source=str(path))
    return frame


def build() -> dict:
    files = {name: DATA_DIR / f"{name}.csv" for name in ("X_train", "y_train", "X_test", "y_test")}
    train = read_id_env(files["X_train"])
    test = read_id_env(files["X_test"])
    y_test = pd.read_csv(files["y_test"])
    if not (y_test["id"].astype(str).to_numpy() == test["id"].astype(str).to_numpy()).all():
        raise ValueError("y_test.csv is not row-aligned with X_test.csv")
    years = train["Env"].str.extract(r"_(\d{4})$")[0].astype(int)

    record: dict = {
        "schema": "evaluation-split/v1",
        "frozen_utc": utc_now(),
        "git": git_state(),
        "data": {
            "dir": str(DATA_DIR),
            "files": {name: {"sha256": sha256_file(path), "rows": int(len(pd.read_csv(path, usecols=[0])))}
                      for name, path in files.items()},
            "train": {"rows": int(len(train)), "envs": int(train["Env"].nunique()),
                      "years": [int(years.min()), int(years.max())], "hybrids": int(train["Hybrid"].nunique())},
        },
    }

    env_rows = train["Env"].value_counts()
    leo = {}
    for seed in HEADLINE_SEEDS:
        val_envs = sorted(map(str, compute_leo_val_envs(train[["id", "Env"]], test_year=2024,
                                                        val_fraction=LEO_VAL_FRACTION, seed=seed)))
        val_rows = int(env_rows.loc[val_envs].sum())
        leo[str(seed)] = {
            "val_envs": val_envs,
            "n_val_envs": len(val_envs),
            "n_val_rows": val_rows,
            "n_train_envs": int(train["Env"].nunique() - len(val_envs)),
            "n_train_rows": int(len(train) - val_rows),
        }
    record["leo"] = {"fraction": LEO_VAL_FRACTION, "seeds": list(HEADLINE_SEEDS), "per_seed": leo}

    train_hybrids = set(train["Hybrid"])
    test["novel"] = ~test["Hybrid"].isin(train_hybrids)
    test["tester"] = split_hybrid_parents(test["Hybrid"])[1].astype(str)
    testers = test["tester"].value_counts()
    bench = {
        "rows": int(len(test)), "envs": int(test["Env"].nunique()), "env_list": sorted(test["Env"].unique()),
        "hybrids": int(test["Hybrid"].nunique()),
        "new_hybrid_rows": int(test["novel"].sum()), "known_hybrid_rows": int((~test["novel"]).sum()),
        "tester_rows": {"PHP02": int(testers.get("PHP02", 0)), "LH287": int(testers.get("LH287", 0)),
                        "other": int(testers.drop(["PHP02", "LH287"], errors="ignore").sum())},
    }
    template = RAW_TEST / "1_Submission_Template_2024.csv"
    observed = RAW_TEST / "7_Testing_Observed_Values.csv"
    if template.exists() and observed.exists():
        t = pd.read_csv(template, usecols=["Env", "Hybrid"])
        o = pd.read_csv(observed, usecols=["Env", "Hybrid"])
        keys = lambda f: set(map(tuple, f[["Env", "Hybrid"]].astype(str).values))  # noqa: E731
        withheld = t.merge(o, on=["Env", "Hybrid"], how="left", indicator=True)
        withheld = withheld[withheld["_merge"] == "left_only"].groupby("Env").size().sort_values(ascending=False)
        bench["competition_template"] = {"rows": int(len(t)), "envs": int(t["Env"].nunique()),
                                         "sha256": sha256_file(template)}
        bench["released_observations"] = {"rows": int(len(o)), "sha256": sha256_file(observed)}
        bench["equals_released_observations"] = keys(o) == keys(test)
        bench["template_rows_without_released_yield"] = {str(k): int(v) for k, v in withheld.items()}
    record["benchmark_2024"] = bench

    folds = {}
    for name, path in FOLD_SETS.items():
        if not path.exists():
            folds[name] = {"missing": str(path)}
            continue
        a = pd.read_csv(path)
        per = {}
        for fold_id, g in a.groupby("fold_id", sort=False):
            held = train.iloc[g.loc[g["role"] == "validation", "row_index"].to_numpy()]
            per[str(fold_id)] = {"train_rows": int((g["role"] == "train").sum()),
                                 "validation_rows": int(len(held)), "validation_envs": int(held["Env"].nunique())}
        folds[name] = {"assignments": str(path), "sha256": sha256_file(path), "folds": per}
    record["folds"] = folds
    record["protocol"] = PROTOCOL
    return record


def comparable(record: dict) -> dict:
    """The parts that must not change; provenance and timestamps are excluded."""
    return {k: v for k, v in record.items() if k not in ("frozen_utc", "git")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--verify", action="store_true", help="Re-derive the split and compare with the manifest.")
    args = parser.parse_args(argv)

    record = build()
    if args.verify:
        frozen = json.loads(args.manifest.read_text())
        a, b = comparable(frozen), comparable(json.loads(json.dumps(record, default=str)))
        if a == b:
            print(f"VERIFIED: the split matches {args.manifest} (frozen {frozen['frozen_utc']})")
            return 0
        for key in sorted(set(a) | set(b)):
            if a.get(key) != b.get(key):
                print(f"DIFFERS: {key}")
        return 1
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
    leo = record["leo"]["per_seed"]
    print(f"wrote {args.manifest}")
    for seed, s in leo.items():
        print(f"  seed {seed}: train {s['n_train_rows']:,} rows / {s['n_train_envs']} envs; "
              f"LEO val {s['n_val_rows']:,} rows / {s['n_val_envs']} envs")
    b = record["benchmark_2024"]
    print(f"  2024: {b['rows']:,} rows / {b['envs']} envs; new-hybrid rows {b['new_hybrid_rows']:,}; "
          f"equals released observations: {b.get('equals_released_observations')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
