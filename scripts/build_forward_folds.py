#!/usr/bin/env python3
"""Build year-ahead backtest folds on the new-panel years (2018, 2020, 2022).

G2F brings in a new hybrid panel every other year: in 2018, 2020 and 2022, 84-88% of
rows are hybrids unseen in any earlier year, as in 2024 (88%); the odd years mostly
repeat the previous panel (0-20% new). A year-ahead fold on a new-panel year has the
2024 task's structure: a later year, new environments, mostly new hybrids.

For each year Y:

  train      = every row from years before Y
  validation = every row from year Y, new and known hybrids alike (scored by subset,
               as 2024 is)
  (excluded) = every row from years after Y, so nothing later than Y is trained on

With --near-inbred-year (v2), every fold also holds out that year's new hybrid panel,
the one past panel with near-inbred crosses (het < --near-inbred-het) in numbers:

  - every hybrid first seen in that year leaves training, in every year;
  - its rows from that year are validated (component "near_inbred_<year>"), with the
    near-inbred hybrids subsampled (seeded) to their share among 2024's new hybrids;
    the near-inbred hybrids not drawn are neither trained on nor validated there.

Output (consumed by GxE_Dataset(val_scheme="backtest") and reference_baselines.py):
  assignments.csv.gz  fold_id,row_index,role,id[,component]   (row_index = physical X_train row)
  folds.csv           one summary row per fold and part, plus the 2024 task described the same way
  manifest.json       inputs, parameters, and an X_train identity digest

Reads ids and environments, and with --near-inbred-year the markers of X_train and
X_test for heterozygosity. Never reads yields.

    python scripts/build_forward_folds.py --output-dir data/results/forward_panel_cv/v1
    python scripts/build_forward_folds.py --near-inbred-year 2015 --output-dir data/results/forward_panel_cv/v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from build_cohort_folds import load_row_metadata  # noqa: E402

DEFAULT_YEARS = "2018,2020,2022"


def site(env: pd.Series) -> pd.Series:
    return env.astype(str).str.rsplit("_", n=1).str[0]


def hybrid_het(path: Path) -> pd.Series:
    """Genome-wide heterozygosity per hybrid (share of heterozygous markers)."""
    from analyze_test_structure import read_features
    from cohort_ridge_baseline import N_ENV
    markers = pd.read_csv(path, nrows=0).columns.tolist()[2:-N_ENV]
    rows, _ = read_features(path, markers)
    return rows.drop_duplicates("Hybrid").set_index("Hybrid")["het"]


def describe(fold_id: str, part: str, train: pd.DataFrame, held: pd.DataFrame,
             het: pd.Series | None, near_inbred_het: float) -> dict:
    """The same label-free description for a fold and for the 2024 task."""
    new = ~held["Hybrid"].isin(set(train["Hybrid"]))
    new_rows = held[new]
    summary = {
        "fold_id": fold_id,
        "part": part,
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
    if het is not None:
        new_het = new_rows["Hybrid"].map(het)
        summary["new_near_inbred_hybrid_frac"] = round(
            float((het.reindex(new_rows["Hybrid"].unique()) < near_inbred_het).mean()), 4)
        summary["new_within_env_het_sd"] = round(float(new_het.groupby(new_rows["Env"]).std().mean()), 4)
    return summary


def near_inbred_panel(meta: pd.DataFrame, het: pd.Series, year: int, threshold: float,
                      target_share: float, seed: int) -> tuple[set, set, dict]:
    """Hybrids first seen in `year`: those validated, and all of them (removed from training)."""
    first_year = meta.groupby("Hybrid")["Year"].min()
    panel = sorted(first_year.index[first_year == year])
    panel_het = het.reindex(panel)
    if panel_het.isna().any():
        raise ValueError(f"{int(panel_het.isna().sum())} {year} hybrids have no heterozygosity")
    near_inbred = sorted(panel_het.index[panel_het < threshold])
    others = sorted(panel_het.index[panel_het >= threshold])
    n_keep = min(len(near_inbred), int(round(target_share * len(others) / (1.0 - target_share))))
    kept = sorted(np.random.default_rng(seed).choice(near_inbred, size=n_keep, replace=False).tolist())
    info = {
        "year": year, "het_threshold": threshold, "target_share_2024": round(target_share, 5), "seed": seed,
        "n_panel_hybrids": len(panel), "n_near_inbred": len(near_inbred), "n_near_inbred_validated": n_keep,
        "near_inbred_validated": kept, "near_inbred_not_validated": sorted(set(near_inbred) - set(kept)),
    }
    return set(others) | set(kept), set(panel), info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/maize_data_2014-2023_vs_2024_v2")
    parser.add_argument("--years", default=DEFAULT_YEARS, help="comma list of held-out years")
    parser.add_argument("--near-inbred-year", type=int, default=None,
                        help="also hold out this year's new hybrid panel in every fold (v2: 2015)")
    parser.add_argument("--near-inbred-het", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    data = Path(args.data_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = load_row_metadata(data / "X_train.csv")
    test = load_row_metadata(data / "X_test.csv")
    years = [int(y) for y in args.years.split(",")]

    het = panel_info = None
    validated, removed = set(), set()
    component = None
    if args.near_inbred_year is not None:
        if any(y <= args.near_inbred_year for y in years):
            raise ValueError("--near-inbred-year must precede every held-out year")
        het = pd.concat([hybrid_het(data / "X_train.csv"), hybrid_het(data / "X_test.csv")])
        het = het[~het.index.duplicated()]
        test_new = test.loc[~test["Hybrid"].isin(set(meta["Hybrid"])), "Hybrid"].unique()
        target_share = float((het.reindex(test_new) < args.near_inbred_het).mean())
        validated, removed, panel_info = near_inbred_panel(
            meta, het, args.near_inbred_year, args.near_inbred_het, target_share, args.seed)
        component = f"near_inbred_{args.near_inbred_year}"

    parts, summaries = [], []
    for year in years:
        fold_id = f"fwd_{year}"
        train = meta[(meta["Year"] < year) & ~meta["Hybrid"].isin(removed)]
        held_year = meta[meta["Year"] == year]
        if component is None:
            held = held_year
            roles = [train[["row_index", "id"]].assign(role="train"),
                     held[["row_index", "id"]].assign(role="validation")]
        else:
            held_panel = meta[(meta["Year"] == args.near_inbred_year) & meta["Hybrid"].isin(validated)]
            held = pd.concat([held_year, held_panel])
            roles = [train[["row_index", "id"]].assign(role="train", component=""),
                     held_year[["row_index", "id"]].assign(role="validation", component="year"),
                     held_panel[["row_index", "id"]].assign(role="validation", component=component)]
            if set(held_panel["Hybrid"]) & set(train["Hybrid"]):
                raise AssertionError(f"{fold_id}: a held-out {args.near_inbred_year} hybrid is in training")
            summaries.append(describe(fold_id, "year", train, held_year, het, args.near_inbred_het))
            summaries.append(describe(fold_id, component, train, held_panel, het, args.near_inbred_het))
        if train["Year"].max() >= year or set(train["row_index"]) & set(held["row_index"]):
            raise AssertionError(f"{fold_id}: training overlaps validation or reaches year {year}")
        cols = ["fold_id", "row_index", "role", "id"] + ([] if component is None else ["component"])
        parts.append(pd.concat(roles).assign(fold_id=fold_id)[cols])
        summaries.append(describe(fold_id, "all", train, held, het, args.near_inbred_het))

    reference = describe("test_2024", "all", meta[meta["Year"] < 2024], test, het, args.near_inbred_het)

    pd.concat(parts).to_csv(out / "assignments.csv.gz", index=False)
    folds = pd.DataFrame(summaries + [reference])
    folds.to_csv(out / "folds.csv", index=False)
    identity = hashlib.sha256(meta[["id", "Env"]].to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    manifest = {
        "schema_version": "forward-panel-folds/v1" if component is None else "forward-panel-folds/v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "x_train": str((data / "X_train.csv").resolve()),
        "x_train_n_rows": len(meta),
        "x_train_id_env_sha256": identity,
        "years": years,
        "folds": sorted({s["fold_id"] for s in summaries}),
        "near_inbred_panel": panel_info,
        "note": "folds.csv's last row (test_2024) describes the 2024 task for comparison; it is not a fold",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    pd.set_option("display.width", 250)
    print(folds.set_index(["fold_id", "part"]).T.to_string())
    print(f"wrote {out}/assignments.csv.gz, folds.csv, manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
