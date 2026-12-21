#!/usr/bin/env python3
"""Build secondary-trait targets for auxiliary supervision of the genotype encoder.

G2F records several traits beside yield on the same plots. On the year-ahead folds a marker
ridge fit on earlier years predicts those traits for *new* hybrids far better than it predicts
yield (flowering 0.39/0.19/0.37 and plant height 0.33/0.31/0.23 within environment, against
0.06/0.02/0.28 for yield), so they carry genomic signal that transfers to new germplasm where
yield's does not. They are training-side targets only: nothing here is needed to predict a year.

Each trait is averaged over a hybrid's replicate plots in an environment and z-scored within that
environment, which makes every auxiliary task a within-environment ranking task like the yield
objective. An environment's statistics come only from that environment's own rows, and every
environment belongs to one year, so no statistic crosses the train/test boundary.

Rows are keyed by (Env, Hybrid); utils/dataset.py maps them onto physical rows through its
metadata and carries a per-trait mask, so a hybrid missing a trait contributes no gradient for it.

Output (read by GxE_Dataset when AUX_TRAITS_PATH is set):
  aux_traits.csv.gz   Env,Hybrid,<trait>_z ...   one row per (Env, Hybrid), NaN where unmeasured
  manifest.json       inputs, coverage per trait, and an identity digest

    python scripts/build_aux_traits.py --output-dir data/results/aux_traits/v1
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

from utils.data_integrity import extract_hybrid_series  # noqa: E402
from utils.provenance import git_state, utc_now  # noqa: E402

# Ordered: the model's auxiliary head has one output per trait, in this order.
DEFAULT_TRAITS = [
    "Pollen_DAP_days",
    "Silk_DAP_days",
    "Plant_Height_cm",
    "Ear_Height_cm",
    "Grain_Moisture",
    "Twt_kg_m3",
]

DEFAULT_TRAIT_PATH = "data/Training_data/1_Training_Trait_Data_2014_2023.csv"
DEFAULT_X_TRAIN = "data/maize_data_2014-2023_vs_2024_v2/X_train.csv"


def build(trait_path: Path, x_train: Path, traits: list[str], min_env_rows: int) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(trait_path, low_memory=False)
    missing = [c for c in traits if c not in raw.columns]
    if missing:
        raise ValueError(f"{trait_path} has no column(s) {missing}")

    # One value per hybrid per environment: the mean over its replicate plots.
    per_cell = raw.groupby(["Env", "Hybrid"], as_index=False)[traits].mean()

    stats = {}
    for trait in traits:
        grp = per_cell.groupby("Env")[trait]
        # An environment that measured a trait on too few hybrids cannot be z-scored usefully.
        enough = grp.transform("count") >= min_env_rows
        centered = (per_cell[trait] - grp.transform("mean")) / grp.transform("std")
        per_cell[trait + "_z"] = centered.where(enough)
        stats[trait] = {
            "n_cells": int(per_cell[trait].notna().sum()),
            "n_cells_z": int(per_cell[trait + "_z"].notna().sum()),
            "n_envs_z": int(per_cell.loc[per_cell[trait + "_z"].notna(), "Env"].nunique()),
        }

    out = per_cell[["Env", "Hybrid"] + [t + "_z" for t in traits]]

    # Coverage against the rows that training will actually see.
    rows = pd.read_csv(x_train, usecols=["id", "Env"])
    rows["Hybrid"] = extract_hybrid_series(rows["id"], rows["Env"], source=str(x_train))
    covered = rows.merge(out, on=["Env", "Hybrid"], how="left")
    coverage = {
        t: round(float(covered[t + "_z"].notna().mean()), 4) for t in traits
    }
    coverage["any_trait"] = round(
        float(covered[[t + "_z" for t in traits]].notna().any(axis=1).mean()), 4
    )

    manifest = {
        "schema_version": "aux-traits/v1",
        "created_utc": utc_now(),
        "git": git_state(),
        "trait_path": str(trait_path),
        "x_train": str(x_train),
        "x_train_n_rows": int(len(rows)),
        "traits": traits,
        "min_env_rows": min_env_rows,
        "per_trait": stats,
        "x_train_row_coverage": coverage,
        "n_cells": int(len(out)),
        "n_envs": int(out["Env"].nunique()),
    }
    return out, manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--trait-path", default=DEFAULT_TRAIT_PATH)
    ap.add_argument("--x-train", default=DEFAULT_X_TRAIN)
    ap.add_argument("--traits", nargs="+", default=DEFAULT_TRAITS)
    ap.add_argument("--min-env-rows", type=int, default=10,
                    help="environments with fewer measured hybrids are left unscored for that trait")
    args = ap.parse_args(argv)

    out, manifest = build(Path(args.trait_path), Path(args.x_train), list(args.traits), args.min_env_rows)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "aux_traits.csv.gz"
    out.to_csv(target, index=False)
    manifest["aux_traits_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    print(f"[aux-traits] {len(out)} (Env, Hybrid) cells over {manifest['n_envs']} environments")
    for trait in args.traits:
        s = manifest["per_trait"][trait]
        print(f"  {trait:<20} z-scored cells {s['n_cells_z']:>6} in {s['n_envs_z']:>3} envs "
              f"| X_train rows covered {manifest['x_train_row_coverage'][trait]:.3f}")
    print(f"  {'any trait':<20} {'':>23} | X_train rows covered "
          f"{manifest['x_train_row_coverage']['any_trait']:.3f}")
    print(f"[aux-traits] wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
