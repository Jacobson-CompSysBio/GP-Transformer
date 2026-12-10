#!/usr/bin/env python3
"""Read the LEO split x initialization test (docs/DEVELOPMENT_PLAN.md, 2026-12-09 entry).

  python scripts/analyze_split_init.py --job <paper_2024_cells job id>

Each cell (training seed S, LEO seed L) is found through
logs/ckpt_ids/checkpoint_dir_<job>_s<S>l<L>.txt. The script reports the pre-registered
checks and reads; check_run_against_split.py covers R0(a).

  R0  (b) initial-weight fingerprints match within each training seed;
      (c) cells 1:1 and 3:3 reproduce 6119750 and 6119749 (selected epoch, LEO, 2024 new).
  R1  split and init effects on 2024 new-hybrid PCC at the recipe checkpoint (best_leo).
  R2  the same effects at each fixed epoch from 100 to 1000, and their mean.
  R3  within each run, Spearman(LEO, 2024 new-hybrid PCC) over the fixed epochs, and the
      best fixed epoch for 2024 new hybrids against the recipe's epoch.

2024 is scored as in score_predictions.py: eval.py's calibrated predictions (Pred), one mean
pair per (Env, Hybrid), macro over environments, undefined r = 0. LEO at a fixed epoch is the
validation score stored in that epoch's checkpoint.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.scoring import prediction_metrics  # noqa: E402

CELLS = [(3, 1), (1, 3), (1, 1), (3, 3)]  # (training seed, LEO seed), run order
MATCHED_EPOCHS = [100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
# R0(c) references: the 12-08 real-arm runs (selected epoch, LEO there, 2024 new-hybrid PCC)
ORIGINALS = {(1, 1): ("6119750", 300, 0.332), (3, 3): ("6119749", 718, 0.234)}
RESULTS = Path("data/results")
EFFECT_BAR, NOISE = 0.04, 0.02


def score_2024(path: Path) -> dict:
    frame = pd.read_csv(path, usecols=["Env", "Hybrid", "Actual", "Pred", "novel_hybrid"])
    novel = frame["novel_hybrid"].astype(bool)
    return {
        "pcc_all": prediction_metrics(frame)[0]["env_pcc"],
        "pcc_new": prediction_metrics(frame[novel])[0]["env_pcc"],
        "pcc_known": prediction_metrics(frame[~novel])[0]["env_pcc"],
    }


def load_cell(job: str, seed: int, leo_seed: int) -> dict | None:
    key_file = Path(f"logs/ckpt_ids/checkpoint_dir_{job}_s{seed}l{leo_seed}.txt")
    if not key_file.exists():
        return None
    run_dir = Path(key_file.read_text().strip())
    run = run_dir.name
    record = json.loads((run_dir / "data_use.json").read_text())["training"]
    manifest = json.loads((run_dir / "checkpoint_manifest.json").read_text())
    best = manifest["aliases"]["best_leo"]
    rows = []
    recipe_file = RESULTS / f"{run}_scored_predictions.csv"
    if recipe_file.exists():
        rows.append({"checkpoint": "best_leo", "epoch": int(best["epoch"]),
                     "leo": float(best["val_env_avg_pearson"]), **score_2024(recipe_file)})
    for ckpt in sorted(run_dir.glob("epoch_*.pt")):
        scored = RESULTS / f"{run}_{ckpt.stem}_scored_predictions.csv"
        if not scored.exists():
            continue
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        rows.append({"checkpoint": ckpt.stem, "epoch": int(payload["epoch"]),
                     "leo": float(payload["val_env_avg_pearson"]), **score_2024(scored)})
    return {
        "seed": seed, "leo_seed": leo_seed, "run": run,
        "leo_seed_recorded": record["validation"]["leo_seed"],
        "init_sha256": record.get("init_weights_sha256"),
        "selected_epoch": int(best["epoch"]),
        "selection_closed_epoch": manifest.get("leo_selection_closed_epoch"),
        "scores": pd.DataFrame(rows).assign(seed=seed, leo_seed=leo_seed),
    }


def effects(values: dict[tuple[int, int], float]) -> dict:
    """Split (LEO 1 - LEO 3) and init (seed 1 - seed 3) effects over the available pairs."""
    split = [values[(s, 1)] - values[(s, 3)] for s in (1, 3) if (s, 1) in values and (s, 3) in values]
    init = [values[(1, l)] - values[(3, l)] for l in (1, 3) if (1, l) in values and (3, l) in values]
    out = {"split": float(np.mean(split)) if split else np.nan, "init": float(np.mean(init)) if init else np.nan,
           "n_split_pairs": len(split), "n_init_pairs": len(init)}
    out["interaction"] = (values[(1, 1)] - values[(1, 3)] - values[(3, 1)] + values[(3, 3)]
                          if len(values) == 4 else np.nan)
    return out


def r1_read(split: float, init: float) -> str:
    s, i = abs(split), abs(init)
    if s >= EFFECT_BAR and s >= 2 * i:
        return "split"
    if i >= EFFECT_BAR and i >= 2 * s:
        return "init"
    if s >= EFFECT_BAR and i >= EFFECT_BAR:
        return "both"
    return "neither"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", required=True, help="paper_2024_cells.slurm job id")
    parser.add_argument("--output-dir", help="default data/results/split_init/<job>")
    args = parser.parse_args(argv)
    out = Path(args.output_dir or f"data/results/split_init/{args.job}")
    out.mkdir(parents=True, exist_ok=True)

    cells = {(s, l): c for s, l in CELLS if (c := load_cell(args.job, s, l)) is not None}
    if not cells:
        print(f"no cells found for job {args.job}")
        return 1
    scores = pd.concat([c["scores"] for c in cells.values()], ignore_index=True)
    scores.to_csv(out / "cell_scores.csv", index=False)
    summary: dict = {"job": args.job, "cells": {}}

    print("== cells ==")
    for (s, l), c in cells.items():
        print(f"{s}:{l} selected epoch {c['selected_epoch']}, selection closed at {c['selection_closed_epoch']}, "
              f"LEO seed recorded {c['leo_seed_recorded']}, init {str(c['init_sha256'])[:16]}, "
              f"{(c['scores'].checkpoint != 'best_leo').sum()} fixed epochs scored")
        summary["cells"][f"{s}:{l}"] = {k: c[k] for k in ("run", "selected_epoch", "selection_closed_epoch",
                                                          "leo_seed_recorded", "init_sha256")}

    print("\n== R0(b) initial weights within each training seed ==")
    r0b = {}
    for s in (1, 3):
        hashes = {l: cells[(s, l)]["init_sha256"] for l in (1, 3) if (s, l) in cells}
        r0b[s] = len(hashes) == 2 and len(set(hashes.values())) == 1
        print(f"seed {s}: {'match' if r0b[s] else 'MISMATCH or missing'} {hashes}")
    summary["r0b_pass"] = all(r0b.values())

    print("\n== R0(c) corner reproduction ==")
    r0c = {}
    for cell, (job, epoch, new_ref) in ORIGINALS.items():
        if cell not in cells:
            print(f"{cell[0]}:{cell[1]} not run")
            continue
        manifest = json.loads(Path(glob.glob(f"checkpoints/*_s{cell[0]}_j{job}_a*/checkpoint_manifest.json")[0]).read_text())
        leo_ref = manifest["aliases"]["best_leo"]["val_env_avg_pearson"]
        recipe = cells[cell]["scores"].query("checkpoint == 'best_leo'")
        new = float(recipe["pcc_new"].iloc[0]) if len(recipe) else np.nan
        leo = float(recipe["leo"].iloc[0]) if len(recipe) else np.nan
        same_pick = cells[cell]["selected_epoch"] == epoch or abs(leo - leo_ref) <= 1e-3
        r0c[f"{cell[0]}:{cell[1]}"] = bool(same_pick and abs(new - new_ref) <= NOISE)
        print(f"{cell[0]}:{cell[1]} epoch {cells[cell]['selected_epoch']} vs {epoch}, LEO {leo:.5f} vs {leo_ref:.5f}, "
              f"2024 new {new:.3f} vs {new_ref:.3f} -> {'pass' if r0c[f'{cell[0]}:{cell[1]}'] else 'FAIL'}")
    summary["r0c"] = r0c

    recipe = scores[scores.checkpoint == "best_leo"]
    print("\n== R1 at the recipe checkpoint (2024 new hybrids) ==")
    print(recipe.pivot_table(index="seed", columns="leo_seed", values=["pcc_new", "pcc_all", "pcc_known"]).round(3).to_string())
    r1 = effects({(r.seed, r.leo_seed): r.pcc_new for r in recipe.itertuples()})
    r1["read"] = r1_read(r1["split"], r1["init"]) if np.isfinite(r1["split"]) and np.isfinite(r1["init"]) else "incomplete"
    print(f"split effect {r1['split']:+.3f}, init effect {r1['init']:+.3f}, interaction {r1['interaction']:+.3f} -> {r1['read']}")
    summary["r1"] = r1

    print("\n== R2 at matched fixed epochs (2024 new hybrids) ==")
    fixed = scores[scores.checkpoint != "best_leo"]
    per_epoch = []
    for epoch in MATCHED_EPOCHS:
        at = fixed[fixed.epoch == epoch]
        e = effects({(r.seed, r.leo_seed): r.pcc_new for r in at.itertuples()})
        per_epoch.append({"epoch": epoch, "n_cells": len(at), **e})
    per_epoch = pd.DataFrame(per_epoch)
    per_epoch.to_csv(out / "matched_epoch_effects.csv", index=False)
    print(per_epoch.round(3).to_string(index=False))
    r2 = {"mean_split": float(per_epoch["split"].mean()), "mean_init": float(per_epoch["init"].mean())}
    if r1["read"] in ("split", "both"):
        ratio = r2["mean_split"] / r1["split"]
        r2["split_ratio"] = ratio
        r2["read"] = "through stopping epoch" if ratio < 0.5 else "through training data"
    else:
        r2["read"] = "not applicable (R1 is not split or both)"
    print(f"mean over matched epochs: split {r2['mean_split']:+.3f}, init {r2['mean_init']:+.3f} -> {r2['read']}")
    summary["r2"] = r2

    print("\n== R3 within each run ==")
    r3 = {}
    for (s, l), c in cells.items():
        f = c["scores"][c["scores"].checkpoint != "best_leo"].sort_values("epoch")
        if len(f) < 3:
            continue
        rho = spearmanr(f["leo"], f["pcc_new"])[0]
        best = f.loc[f["pcc_new"].idxmax()]
        r3[f"{s}:{l}"] = {"spearman_leo_vs_2024_new": float(rho), "best_fixed_epoch_2024_new": int(best.epoch),
                          "best_fixed_pcc_new": float(best.pcc_new), "recipe_epoch": c["selected_epoch"]}
        print(f"{s}:{l} Spearman(LEO, 2024 new) {rho:+.2f}; best fixed epoch {int(best.epoch)} "
              f"(new {best.pcc_new:.3f}) vs recipe epoch {c['selected_epoch']}")
    summary["r3"] = r3

    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\n[INFO] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
