#!/usr/bin/env python3
"""Build year-ahead folds on the new-panel years (2018, 2020, 2022).

G2F brings in a new hybrid panel every other year: in 2018, 2020 and 2022, 84-88% of
rows are hybrids unseen in any earlier year, as in 2024 (88%); the odd years mostly
repeat the previous panel (0-20% new). A year-ahead fold on a new-panel year has the
2024 task's structure: a later year, new environments, mostly new hybrids.

For each year Y:

  train      = every row from years before Y
  validation = every row from year Y, new and known hybrids alike (scored by subset,
               as 2024 is)
  (excluded) = every row from years after Y, so nothing later than Y is trained on

Output (read by GxE_Dataset(val_scheme="backtest") and scripts/reference_baselines.py):
  assignments.csv.gz  fold_id,row_index,role,id   (row_index = physical X_train row)
  folds.csv           one summary row per fold, plus the 2024 task described the same way
  manifest.json       inputs and an X_train identity digest

Reads ids and environments only, never yields.

    python scripts/build_forward_folds.py --output-dir data/results/forward_panel_cv/v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.data_integrity import extract_hybrid_series, split_hybrid_parents  # noqa: E402
from utils.provenance import git_state, utc_now  # noqa: E402

DEFAULT_YEARS = "2018,2020,2022"


def load_row_metadata(x_path: Path) -> pd.DataFrame:
    meta = pd.read_csv(x_path, usecols=["id", "Env"])
    meta["row_index"] = range(len(meta))
    meta["Year"] = meta["Env"].astype(str).str.extract(r"(\d{4})$")[0].astype(int)
    meta["Hybrid"] = extract_hybrid_series(meta["id"], meta["Env"], source=str(x_path))
    meta["parent1"], meta["parent2"] = split_hybrid_parents(meta["Hybrid"], strict=False)
    return meta


def site(env: pd.Series) -> pd.Series:
    return env.astype(str).str.rsplit("_", n=1).str[0]


def describe(fold_id: str, train: pd.DataFrame, held: pd.DataFrame) -> dict:
    """The same label-free description for a fold and for the 2024 task."""
    new = ~held["Hybrid"].isin(set(train["Hybrid"]))
    new_rows = held[new]
    return {
        "fold_id": fold_id,
        "n_train_rows": len(train),
        "n_train_envs": train["Env"].nunique(),
        "train_years": f"{train['Year'].min()}-{train['Year'].max()}",
        "n_validation_rows": len(held),
        "n_validation_envs": held["Env"].nunique(),
        "n_validation_hybrids": held["Hybrid"].nunique(),
        "new_hybrid_row_frac": round(float(new.mean()), 3),
        "n_new_hybrids": new_rows["Hybrid"].nunique(),
        "new_lines_seen_frac": round(float(new_rows["parent1"].isin(set(train["parent1"])).mean()), 3),
        "new_testers": json.dumps(new_rows["parent2"].value_counts(normalize=True).head(4).round(3).to_dict()),
        "new_tester_seen_frac": round(float(new_rows["parent2"].isin(set(train["parent2"])).mean()), 3),
        "validation_sites_seen_frac": round(float(site(held["Env"]).isin(set(site(train["Env"]))).mean()), 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/maize_data_2014-2023_vs_2024_v2")
    parser.add_argument("--years", default=DEFAULT_YEARS, help="comma list of held-out years")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    data = Path(args.data_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = load_row_metadata(data / "X_train.csv")
    test = load_row_metadata(data / "X_test.csv")
    years = [int(y) for y in args.years.split(",")]

    parts, summaries = [], []
    for year in years:
        fold_id = f"fwd_{year}"
        train = meta[meta["Year"] < year]
        held = meta[meta["Year"] == year]
        if train["Year"].max() >= year or set(train["row_index"]) & set(held["row_index"]):
            raise AssertionError(f"{fold_id}: training overlaps validation or reaches year {year}")
        roles = [train[["row_index", "id"]].assign(role="train"),
                 held[["row_index", "id"]].assign(role="validation")]
        parts.append(pd.concat(roles).assign(fold_id=fold_id)[["fold_id", "row_index", "role", "id"]])
        summaries.append(describe(fold_id, train, held))
    reference = describe("test_2024", meta[meta["Year"] < 2024], test)

    pd.concat(parts).to_csv(out / "assignments.csv.gz", index=False)
    folds = pd.DataFrame(summaries + [reference])
    folds.to_csv(out / "folds.csv", index=False)
    identity = hashlib.sha256(meta[["id", "Env"]].to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()
    manifest = {
        "schema_version": "forward-panel-folds/v1",
        "created_utc": utc_now(),
        "git_commit": git_state()["commit"],
        "x_train": str((data / "X_train.csv").resolve()),
        "x_train_n_rows": len(meta),
        "x_train_id_env_sha256": identity,
        "years": years,
        "folds": [s["fold_id"] for s in summaries],
        "note": "folds.csv's last row (test_2024) describes the 2024 task for comparison; it is not a fold",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    pd.set_option("display.width", 250)
    print(folds.set_index("fold_id").T.to_string())
    print(f"wrote {out}/assignments.csv.gz, folds.csv, manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
