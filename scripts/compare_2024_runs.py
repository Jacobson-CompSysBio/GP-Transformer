#!/usr/bin/env python3
"""Pre-registered retrospective comparison of paper_recipe_v2 with the frozen recipe on 2024.

DEVELOPMENT_PLAN.md, 2026-12-17, "paper_recipe_v2 on 2024, retrospective". Both recipes train on every
2014-2023 environment (FULL_DATA) with no checkpoint selected. V2 is the treatment job's equal-weight
average of within-environment z-scored predictions over epochs 25-400 (every 25) x seeds 1-5; V1 is the
same average for job 6156679 (the 2026-12-11 entry's fulldata_avg).

  R0  before any 2024 score is read: each treatment run passes check_run_against_split (full data,
      recipe paper_recipe_v2), carries the wide path, has every fixed epoch scored, and seeds 1-3
      start from the initial weights of the wide fold runs (job 6189795; the hash does not depend on
      the training rows).
  V1  primary: V2 minus V1 on 2024 new hybrids, paired environment bootstrap (score_predictions.py).
  V2  V2 minus V1 on all rows and on known hybrids.
  V3  V2 and V1 minus ridge + het on new hybrids.
  V4  descriptive: V2 minus V1 per seed; within-family PCC for 2024 families of 30+ new hybrids;
      the wide path alone (additive codes times its learned weights, averaged as V2).

    python scripts/compare_2024_runs.py --job <paper_2024_cells.slurm job> [--rerun SEED:JOB ...]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.analyze_full_data import REFERENCES, scores, zscore_average  # noqa: E402
from scripts.analyze_test_structure import read_features  # noqa: E402
from scripts.check_run_against_split import check as check_split  # noqa: E402
from scripts.cohort_ridge_baseline import N_ENV  # noqa: E402
from scripts.diagnose_tester_families import MIN_FAMILY, cells, within_family  # noqa: E402
from utils.provenance import git_state, invocation, utc_now, write_json  # noqa: E402

CONTROL_JOB = "6156679"
WIDE_FOLD_JOB = "6189795"
SEEDS = [1, 2, 3, 4, 5]
EPOCHS = list(range(25, 401, 25))
RESULTS = REPO / "data" / "results"
MARGIN = 0.02
PRED_COLUMNS = ["Env", "Hybrid", "Actual", "Pred", "novel_hybrid", "tester"]
REFERENCE_MODELS = {"ridge_het": "ridge_het.csv.gz", "het_only": "het_only.csv.gz", "ridge": "ridge.csv.gz"}


def run_dir(job: str, seed: int, fold: str | None = None) -> Path | None:
    id_file = REPO / "logs" / "ckpt_ids" / f"checkpoint_dir_{job}_s{seed}l{seed}{'_' + fold if fold else ''}.txt"
    return Path(id_file.read_text().strip()) if id_file.exists() else None


def prediction_path(path: Path, epoch: int) -> Path:
    return RESULTS / f"{path.name}_epoch_{epoch:04d}_scored_predictions.csv"


def init_sha(path: Path) -> str:
    return json.loads((path / "data_use.json").read_text())["training"].get("init_weights_sha256", "")[:16]


def wide_path_frame(path: Path, epoch: int, keys: pd.DataFrame, codes: pd.DataFrame) -> pd.DataFrame:
    state = torch.load(path / f"epoch_{epoch:04d}.pt", map_location="cpu", weights_only=False)["model"]
    if "wide_weight" not in state:
        raise SystemExit(f"{path.name} epoch {epoch}: checkpoint has no wide path")
    weight = state["wide_weight"].float().numpy().ravel()
    if weight.size != codes.shape[1]:
        raise SystemExit(f"{path.name}: wide path has {weight.size} weights for {codes.shape[1]} markers")
    return keys.assign(Pred=codes.loc[keys["Hybrid"]].to_numpy() @ weight)


def read(diff: float, lo: float, hi: float) -> str:
    if diff >= MARGIN and lo > 0:
        return "v2 better"
    if diff <= -MARGIN and hi < 0:
        return "v2 worse"
    return "no clear difference"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", required=True, help="treatment job (paper_2024_cells.slurm)")
    parser.add_argument("--control-job", default=CONTROL_JOB)
    parser.add_argument("--rerun", nargs="+", default=[], metavar="SEED:JOB",
                        help="treatment seeds rerun in another job after an infrastructure failure")
    parser.add_argument("--data-dir", default="data/maize_data_2014-2023_vs_2024_v2")
    parser.add_argument("--output-dir")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="smoke tests only")
    parser.add_argument("--epochs", type=int, nargs="+", default=EPOCHS, help="smoke tests only")
    args = parser.parse_args()
    full_run = args.seeds == SEEDS and args.epochs == EPOCHS
    out = Path(args.output_dir or RESULTS / "v2_2024" / f"{args.job}_vs_{args.control_job}")
    (out / "ensembles").mkdir(parents=True, exist_ok=True)
    frozen = json.loads((REPO / "configs" / "evaluation_split_v1.json").read_text())
    reruns = {int(seed): job for seed, job in (r.split(":") for r in args.rerun)}
    summary: dict = {"job": args.job, "control_job": args.control_job, "runs": {},
                     "reruns": {f"s{seed}": job for seed, job in reruns.items()}, "full_run": full_run}

    # R0 ---------------------------------------------------------------------------------------
    print("== R0 checks (treatment runs; no 2024 score read) ==")
    treated, control = {}, {}
    for seed in args.seeds:
        path = run_dir(reruns.get(seed, args.job), seed)
        if path is None:
            summary["runs"][f"s{seed}"] = ["not run"]
            print(f"seed {seed}: not run")
            continue
        problems = check_split(path, frozen, "paper_recipe_v2")
        training = json.loads((path / "data_use.json").read_text())["training"]
        if not training["validation"].get("full_data"):
            problems.append("not a full-data run")
        if "wide+" not in path.name:
            problems.append("run name has no wide+ tag")
        fold_run = run_dir(WIDE_FOLD_JOB, seed, "fwd_2018")
        if fold_run is not None and init_sha(path) != init_sha(fold_run):
            problems.append(f"initial weights {init_sha(path)} != {init_sha(fold_run)} (job {WIDE_FOLD_JOB})")
        missing = [e for e in args.epochs if not prediction_path(path, e).exists()]
        if missing:
            problems.append(f"fixed epochs not scored: {missing}")
        base = run_dir(args.control_job, seed)
        if base is None or any(not prediction_path(base, e).exists() for e in args.epochs):
            problems.append(f"control job {args.control_job} lacks seed {seed} at these epochs")
        treated[seed], control[seed] = path, base
        summary["runs"][f"s{seed}"] = problems
        print(f"seed {seed}: init {init_sha(path)} {'OK' if not problems else 'PROBLEMS ' + '; '.join(problems)}")
    summary["r0_pass"] = all(not p for p in summary["runs"].values())
    write_json(out / "summary.json", summary)
    if not summary["r0_pass"]:
        raise SystemExit("R0 failed: no 2024 score is read")

    # prediction sets ------------------------------------------------------------------------
    preds = {"v2": {}, "v1": {}}
    for seed in args.seeds:
        for epoch in args.epochs:
            preds["v2"][(seed, epoch)] = pd.read_csv(prediction_path(treated[seed], epoch), usecols=PRED_COLUMNS)
            preds["v1"][(seed, epoch)] = pd.read_csv(prediction_path(control[seed], epoch), usecols=PRED_COLUMNS)
    rows = preds["v1"][(args.seeds[0], args.epochs[0])]
    for name, sets in preds.items():
        for key, frame in sets.items():
            if len(frame) != len(rows) or not frame[["Env", "Hybrid"]].equals(rows[["Env", "Hybrid"]]):
                raise SystemExit(f"{name} seed {key[0]} epoch {key[1]}: rows differ from the control's")
    keys = rows[["Env", "Hybrid"]].drop_duplicates().reset_index(drop=True)
    marker_cols = pd.read_csv(Path(args.data_dir) / "X_train.csv", nrows=0).columns.tolist()[2:-N_ENV]
    _, genotypes = read_features(Path(args.data_dir) / "X_test.csv", marker_cols)
    names = pd.Index(sorted(genotypes))
    codes = pd.DataFrame(np.rint(2.0 * np.stack([genotypes[h] for h in names])) - 1.0, index=names)
    wide = [wide_path_frame(treated[s], e, keys, codes) for s in args.seeds for e in args.epochs]

    ensembles = {"v2_avg": list(preds["v2"].values()), "v1_avg": list(preds["v1"].values()), "wide_path": wide}
    for seed in args.seeds:
        for name in ("v2", "v1"):
            ensembles[f"{name}_s{seed}"] = [preds[name][(seed, e)] for e in args.epochs]
    paths = {}
    for name, members in ensembles.items():
        paths[name] = out / "ensembles" / f"{name}.csv"
        zscore_average(members).to_csv(paths[name], index=False)

    # V1-V3: the shared scorer ---------------------------------------------------------------
    command = [sys.executable, str(REPO / "scripts" / "score_predictions.py"), "--output-dir", str(out / "scored")]
    for name in ("v2_avg", "v1_avg", "wide_path"):
        command += ["--model", name, str(paths[name]), "--rank-only", name]
    for name, file in REFERENCE_MODELS.items():
        command += ["--model", name, str(REFERENCES / file)]
    command += ["--rank-only", "ridge_het", "--reference", "v1_avg", "--reference", "ridge_het"]
    print("\n== scorer ==", flush=True)
    subprocess.run(command, check=True, cwd=REPO)
    scored = pd.read_csv(out / "scored" / "scores.csv").set_index(["subset", "model"])
    paired = pd.read_csv(out / "scored" / "paired.csv").set_index(["subset", "model", "reference"])

    if full_run:
        reference = pd.read_csv(RESULTS / "full_data" / args.control_job / "scored" / "scores.csv")
        reference = reference.set_index(["subset", "model"]).loc[("new", "fulldata_avg"), "env_pcc"]
        gap = abs(scored.loc[("new", "v1_avg"), "env_pcc"] - reference)
        print(f"[CHECK] V1 new-hybrid PCC vs the 2026-12-11 entry's fulldata_avg: |diff| {gap:.2e}")
        if gap > 1e-9:
            raise SystemExit("V1 does not reproduce job 6156679's fulldata_avg")

    pd.set_option("display.width", 200)
    print("\n== 2024 macro env-PCC [95% environment bootstrap] ==")
    table = scored["env_pcc"].unstack("subset")[["new", "all", "known"]]
    print(table.round(3).to_string())

    def pair(subset: str, model: str, reference: str) -> dict:
        row = paired.loc[(subset, model, reference)]
        result = {"diff": float(row["diff"]), "lo": float(row["diff_lo"]), "hi": float(row["diff_hi"]),
                  "envs_better": int(row["envs_model_better"]), "n_envs": int(row["n_envs"])}
        print(f"{subset:5s} {model} - {reference}: {row['diff']:+.3f} [{row['diff_lo']:+.3f}, {row['diff_hi']:+.3f}]"
              f", better in {int(row['envs_model_better'])} of {int(row['n_envs'])} environments")
        return result

    print("\n== V1 (primary), V2, V3: paired differences ==")
    for subset, key in (("new", "v1"), ("all", "v2_all"), ("known", "v2_known")):
        result = pair(subset, "v2_avg", "v1_avg")
        summary[key] = {**result, "read": read(result["diff"], result["lo"], result["hi"])}
    summary["v3"] = {name: pair("new", name, "ridge_het") for name in ("v2_avg", "v1_avg")}
    print(f"-> V1 (new): {summary['v1']['read']}; all rows: {summary['v2_all']['read']}; "
          f"known: {summary['v2_known']['read']}")
    summary["scores"] = {f"{s}/{m}": float(v) for (s, m), v in scored["env_pcc"].items()}

    # V4: descriptive ------------------------------------------------------------------------
    print("\n== V4 per seed (16-epoch average; new / all / known) ==")
    truth = rows[["Env", "Hybrid", "Actual", "novel_hybrid"]]  # plot rows: prediction_metrics averages them
    by_seed = []
    for seed in args.seeds:
        entry = {"seed": seed}
        for name in ("v2", "v1"):
            frame = truth.merge(pd.read_csv(paths[f"{name}_s{seed}"]), on=["Env", "Hybrid"])
            entry.update({f"{name}_{k[4:]}": v for k, v in scores(frame).items()})
        by_seed.append(entry)
    by_seed = pd.DataFrame(by_seed).set_index("seed")
    for subset in ("new", "all", "known"):
        by_seed[f"diff_{subset}"] = by_seed[f"v2_{subset}"] - by_seed[f"v1_{subset}"]
    by_seed.to_csv(out / "by_seed.csv")
    print(by_seed.round(3).to_string())
    summary["v4_seeds_v2_ahead_new"] = int((by_seed["diff_new"] > 0).sum())

    print(f"\n== V4 within-family PCC among new hybrids (families >= {MIN_FAMILY}) ==")
    frame = rows.rename(columns={"Actual": "y"})
    for name in ("v2_avg", "v1_avg", "wide_path"):
        frame = frame.merge(pd.read_csv(paths[name]).rename(columns={"Pred": name}), on=["Env", "Hybrid"])
    for name, file in REFERENCE_MODELS.items():
        ref = pd.read_csv(REFERENCES / file).groupby(["Env", "Hybrid"], as_index=False)["Pred"].mean()
        frame = frame.merge(ref.rename(columns={"Pred": name}), on=["Env", "Hybrid"], how="left")
    columns = ["y", "v2_avg", "v1_avg", "wide_path", *REFERENCE_MODELS]
    pairs = cells(frame[frame["novel_hybrid"].astype(bool)], columns)
    sizes = pairs.groupby("tester")["Hybrid"].nunique()
    families = sorted(sizes[sizes >= MIN_FAMILY].index)
    family = pd.concat([within_family(pairs, families, name).assign(model=name) for name in columns[1:]])
    family.to_csv(out / "within_family.csv", index=False)
    print(family.pivot_table(index=["tester", "n_hybrids", "n_envs"], columns="model", values="pcc")
          .round(3).to_string())
    summary["v4_within_family"] = {f"{r.tester}/{r.model}": float(r.pcc) for r in family.itertuples()}

    write_json(out / "summary.json", summary)
    write_json(out / "manifest.json", {"created_utc": utc_now(), "git": git_state(), "invocation": invocation()})
    print(f"\n[INFO] wrote {out}")


if __name__ == "__main__":
    main()
