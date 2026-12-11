#!/usr/bin/env python3
"""Pre-registered analysis of the LEO-free full-data test (DEVELOPMENT_PLAN.md, 2026-12-11 entry).

Five runs of the frozen recipe (seeds 1-5) train on every 2014-2023 environment
(FULL_DATA=True), with no checkpoint selected; each is scored on 2024 at fixed epochs.

  R0  before any 2024 score: each run passes check_run_against_split (full data), has every
      fixed-epoch checkpoint scored, and seeds 1 and 3 start from the initial weights of job
      6135835.
  R1  primary. 2024 new-hybrid macro env-PCC of the checkpoint-and-seed average (within-env
      z-scores of every checkpoint from epoch 25 to 400, every 25 epochs, over the 5 seeds)
      minus that of the LEO-selected seed ensemble of the aligned real-env runs (6119749
      seeds 1-3). Paired environment-bootstrap interval from scripts/score_predictions.py.
      Same with the full-data seeds 1-3 only (matched seeds).
  R2  seed spread: SD over the 5 seeds of single-checkpoint new-hybrid PCC at epochs 150,
      300 and 1000, against the split x init cells (0.018, 0.043, 0.045).
  R3  shape: each seed's best fixed epoch on 2024 new hybrids, and the change from 150 to 1000.
  R4  label-free, descriptive: agreement between seeds on 2024 new hybrids at each epoch, and
      each checkpoint's within-env correlation with heterozygosity; their Spearman with the
      seed-mean new-hybrid PCC over epochs.

    python scripts/analyze_full_data.py --job <paper_2024_cells.slurm job id>
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from check_run_against_split import check as check_split  # noqa: E402
from diagnose_split_init import agreement  # noqa: E402
from utils.scoring import prediction_metrics  # noqa: E402

SEEDS = [1, 2, 3, 4, 5]
GRID = list(range(25, 401, 25)) + [500, 600, 700, 800, 900, 1000]
AVERAGE_EPOCHS = list(range(25, 401, 25))  # the recipe's cosine horizon: min(2 x patience, epochs)
SPREAD_EPOCHS = {150: 0.018, 300: 0.043, 1000: 0.045}  # split x init cells' SD (job 6135835)
INIT_SHA256 = {1: "55d4598c73a1cfde", 3: "e0d2076b64a7ea07"}  # job 6135835
RESULTS = REPO / "data" / "results"
LEO_SELECTED = [RESULTS / f"fulltf+strat+leo+affcal+contre_econtr0.1t0.5_moeenc8e2k256h_shared256h_lb0.01_envpcc_"
                          f"8192gbs_0.0001lr_1e-05wd_3000epochs_200es_1gxe_4heads_256emb_0.15do__s{s}_j{j}_a{s}"
                          f"_scored_predictions.csv"
                for s, j in ((1, 6119750), (2, 6119751), (3, 6119749))]
REFERENCES = RESULTS / "reference_baselines" / "v1" / "2024"
MARGIN = 0.02


def zscore_average(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Equal-weight average of within-env z-scored predictions, one row per (Env, Hybrid)."""
    parts = []
    for frame in frames:
        pairs = frame.groupby(["Env", "Hybrid"], as_index=False)["Pred"].mean()
        grouped = pairs.groupby("Env")["Pred"]
        pairs["Pred"] = (pairs["Pred"] - grouped.transform("mean")) / grouped.transform("std").replace(0, np.nan)
        parts.append(pairs.set_index(["Env", "Hybrid"])["Pred"].fillna(0.0))
    return pd.concat(parts, axis=1).mean(axis=1).rename("Pred").reset_index()


def scores(frame: pd.DataFrame) -> dict:
    novel = frame["novel_hybrid"].astype(bool)
    return {"pcc_all": prediction_metrics(frame)[0]["env_pcc"],
            "pcc_new": prediction_metrics(frame[novel])[0]["env_pcc"],
            "pcc_known": prediction_metrics(frame[~novel])[0]["env_pcc"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--grid", type=int, nargs="+", default=GRID, help="smoke tests only")
    parser.add_argument("--average-epochs", type=int, nargs="+", default=AVERAGE_EPOCHS, help="smoke tests only")
    parser.add_argument("--spread-epochs", type=int, nargs="+", default=list(SPREAD_EPOCHS), help="smoke tests only")
    args = parser.parse_args()
    grid, average_epochs = args.grid, args.average_epochs
    spread = {e: SPREAD_EPOCHS.get(e, np.nan) for e in args.spread_epochs}
    out = Path(args.output_dir or RESULTS / "full_data" / args.job)
    (out / "ensembles").mkdir(parents=True, exist_ok=True)
    frozen = json.loads((REPO / "configs" / "evaluation_split_v1.json").read_text())
    summary: dict = {"job": args.job, "runs": {}}

    # R0 ------------------------------------------------------------------------------------
    print("== R0 checks ==")
    preds: dict[tuple[int, int], pd.DataFrame] = {}
    r0_ok = True
    for seed in SEEDS:
        id_file = REPO / "logs" / "ckpt_ids" / f"checkpoint_dir_{args.job}_s{seed}l{seed}.txt"
        if not id_file.exists():
            print(f"seed {seed}: not run")
            continue
        run_dir = Path(id_file.read_text().strip())
        record = json.loads((run_dir / "data_use.json").read_text())["training"]
        problems = check_split(run_dir, frozen, "paper_recipe_v1")
        if not record["validation"].get("full_data"):
            problems.append("not a full-data run")
        init = record.get("init_weights_sha256", "")[:16]
        if seed in INIT_SHA256 and init != INIT_SHA256[seed]:
            problems.append(f"initial weights {init} != {INIT_SHA256[seed]} (job 6135835)")
        stem = RESULTS / run_dir.name
        missing = []
        for epoch in grid:
            path = Path(f"{stem}_epoch_{epoch:04d}_scored_predictions.csv")
            if path.exists():
                preds[(seed, epoch)] = pd.read_csv(path, usecols=["Env", "Hybrid", "Actual", "Pred", "novel_hybrid"])
            else:
                missing.append(epoch)
        if missing:
            problems.append(f"fixed epochs not scored: {missing}")
        r0_ok &= not problems
        summary["runs"][seed] = {"run": run_dir.name, "init_sha256": init, "problems": problems}
        print(f"seed {seed}: {'OK' if not problems else 'PROBLEMS ' + '; '.join(problems)}")
    seeds = sorted({s for s, _ in preds})
    summary["r0_pass"] = bool(r0_ok and seeds == SEEDS)

    # per-checkpoint scores ---------------------------------------------------------------
    rows = [{"seed": s, "epoch": e, **scores(f)} for (s, e), f in preds.items()]
    table = pd.DataFrame(rows).sort_values(["seed", "epoch"])
    table.to_csv(out / "checkpoint_scores.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n== 2024 new-hybrid PCC by epoch and seed ==")
    print(table.pivot_table(index="epoch", columns="seed", values="pcc_new").round(3).to_string())

    # R1 ----------------------------------------------------------------------------------
    ensembles = {
        "fulldata_avg": [preds[(s, e)] for s in seeds for e in average_epochs if (s, e) in preds],
        "fulldata_avg_s123": [preds[(s, e)] for s in (1, 2, 3) for e in average_epochs if (s, e) in preds],
        "fulldata_avg_all_epochs": [preds[(s, e)] for s in seeds for e in grid if (s, e) in preds],
        "leo_selected_ens": [pd.read_csv(p, usecols=["Env", "Hybrid", "Pred"]) for p in LEO_SELECTED],
    }
    paths = {}
    for name, members in ensembles.items():
        paths[name] = out / "ensembles" / f"{name}.csv"
        zscore_average(members).to_csv(paths[name], index=False)
        summary.setdefault("ensemble_members", {})[name] = len(members)
    command = [sys.executable, str(REPO / "scripts" / "score_predictions.py"), "--output-dir", str(out / "scored")]
    for name, path in paths.items():
        command += ["--model", name, str(path), "--rank-only", name]
    command += ["--model", "leo_selected_runs", *map(str, LEO_SELECTED),
                "--model", "ridge_het", str(REFERENCES / "ridge_het.csv.gz"), "--rank-only", "ridge_het",
                "--model", "het_only", str(REFERENCES / "het_only.csv.gz"),
                "--reference", "leo_selected_ens"]
    print("\n== R1 scorer ==", flush=True)
    subprocess.run(command, check=True, cwd=REPO)
    paired = pd.read_csv(out / "scored" / "paired.csv")
    r1 = {}
    for name in ("fulldata_avg", "fulldata_avg_s123"):
        row = paired[(paired.model == name) & (paired.subset == "new")].iloc[0]
        if row["diff"] >= MARGIN and row["diff_lo"] > 0:
            read = "LEO-free better"
        elif row["diff"] <= -MARGIN and row["diff_hi"] < 0:
            read = "LEO-free worse"
        else:
            read = "no clear difference"
        r1[name] = {"diff_new": float(row["diff"]), "lo": float(row["diff_lo"]), "hi": float(row["diff_hi"]),
                    "envs_better": int(row["envs_model_better"]), "read": read}
        print(f"R1 {name} - leo_selected_ens, new hybrids: {row['diff']:+.3f} "
              f"[{row['diff_lo']:+.3f}, {row['diff_hi']:+.3f}] -> {read}")
    summary["r1"] = r1

    # R2 ----------------------------------------------------------------------------------
    print("\n== R2 seed spread (SD of single-checkpoint new-hybrid PCC) ==")
    r2 = {}
    for epoch, cells_sd in spread.items():
        values = table[table.epoch == epoch]["pcc_new"]
        r2[epoch] = {"sd": float(values.std()), "range": float(values.max() - values.min()),
                     "n": int(values.size), "split_init_cells_sd": cells_sd}
        print(f"epoch {epoch}: SD {values.std():.3f} (n={values.size}) vs split x init cells {cells_sd:.3f}")
    sd_late = r2[max(spread)]["sd"]
    r2_read = ("removing the LEO split removed most of the late spread" if sd_late <= SPREAD_EPOCHS[1000] / 2
               else "the late spread remains without the LEO split (optimization)")
    summary["r2"] = {"by_epoch": r2, "read": r2_read}
    print(f"-> {r2_read}")

    # R3 ----------------------------------------------------------------------------------
    print("\n== R3 shape ==")
    r3 = {}
    for seed, group in table.groupby("seed"):
        g = group.set_index("epoch")["pcc_new"]
        r3[int(seed)] = {"best_epoch": int(g.idxmax()), "best": float(g.max()),
                         "change_150_1000": float(g.get(max(grid), np.nan) - g.get(150, g.iloc[0]))}
        print(f"seed {seed}: best fixed epoch {g.idxmax()} ({g.max():.3f}); 150 -> 1000 "
              f"{r3[int(seed)]['change_150_1000']:+.3f}")
    n_decline = sum(v["change_150_1000"] <= -MARGIN for v in r3.values())
    summary["r3"] = {"by_seed": r3, "n_seeds_losing_0.02": n_decline,
                     "read": "decline replicates" if n_decline >= 4 else "decline does not replicate"}
    print(f"-> {n_decline} of {len(r3)} seeds lose >= {MARGIN} from 150 to 1000: {summary['r3']['read']}")
    seed_mean = table.groupby("epoch")[["pcc_new", "pcc_all", "pcc_known"]].mean()
    for epoch in sorted(seed_mean.index):
        members = [preds[(s, epoch)] for s in seeds if (s, epoch) in preds]
        merged = members[0][["Env", "Hybrid", "Actual", "novel_hybrid"]].drop_duplicates(["Env", "Hybrid"]).merge(
            zscore_average(members), on=["Env", "Hybrid"])
        seed_mean.loc[epoch, "seed_ensemble_new"] = scores(merged)["pcc_new"]

    # R4 ----------------------------------------------------------------------------------
    het = pd.read_csv(REFERENCES / "het_only.csv.gz", usecols=["Env", "Hybrid", "Pred"])
    for epoch in sorted(seed_mean.index):
        news = {s: preds[(s, epoch)][preds[(s, epoch)]["novel_hybrid"].astype(bool)]
                for s in seeds if (s, epoch) in preds}
        pair_r = [agreement(news[a], news[b]) for a, b in itertools.combinations(sorted(news), 2)]
        seed_mean.loc[epoch, "agreement_new"] = float(np.mean(pair_r)) if pair_r else np.nan
        seed_mean.loc[epoch, "r_het_new"] = float(np.mean([agreement(f, het) for f in news.values()]))
    seed_mean.to_csv(out / "seed_mean_by_epoch.csv")
    print("\n== seed means by epoch (R3/R4) ==")
    print(seed_mean.round(3).to_string())
    r4 = {}
    for column in ("agreement_new", "r_het_new"):
        rho = spearmanr(seed_mean[column], seed_mean["pcc_new"]).correlation
        r4[column] = float(rho)
        print(f"R4 Spearman over epochs, {column} vs seed-mean 2024 new PCC: {rho:+.2f}")
    summary["r4"] = r4

    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\n[INFO] wrote {out}")


if __name__ == "__main__":
    main()
