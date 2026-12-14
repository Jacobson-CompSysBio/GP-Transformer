#!/usr/bin/env python3
"""Pre-registered analysis of the frozen recipe on the year-ahead folds.

DEVELOPMENT_PLAN.md, 2026-12-14, "The frozen recipe on the year-ahead folds". Nine runs (folds
fwd_2018 / fwd_2020 / fwd_2022 x seeds 1-3) of the frozen recipe under the LEO-free rule
(configs/paper_recipe_v1_forward.env), each scored on its fold's year at 16 fixed epochs.
Scored as the step-1 panel and PARaBra were: the same rows, subsets and scorer (score_fold).

  R0  before any fold score is read: every run trained full-data on exactly its fold's training
      rows from a clean commit, reached epoch 400, never read 2024 yields, and has all 16 epochs
      scored on its fold.
  R1  primary. T = the checkpoint-and-seed average (within-env z-scores of epochs 25-400 x seeds
      1-3). T minus ridge + het on new hybrids per fold, with a paired environment bootstrap.
  R2  seed-averaging gain: T minus the mean of the three single-seed checkpoint averages.
  R3  epoch curve: seed-mean single-checkpoint new-hybrid PCC by epoch, the best fixed epoch, and
      T minus the best fixed-epoch seed average.
  R4  T's rank among the 26 panel models and PARaBra, per fold.

    python scripts/analyze_forward_runs.py --job <paper_2024_cells.slurm job id>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.analyze_full_data import zscore_average  # noqa: E402
from scripts.parabra_year_ahead import load_rows  # noqa: E402
from scripts.year_ahead_panel import score_fold  # noqa: E402
from utils.provenance import git_state, invocation, utc_now, write_json  # noqa: E402

FOLDS = {"fwd_2018": 2018, "fwd_2020": 2020, "fwd_2022": 2022}
SEEDS = [1, 2, 3]
EPOCHS = list(range(25, 401, 25))
MARGIN = 0.02
REFERENCES = ("ridge_het_w1", "ridge_l1", "rbf_t1", "het_only", "parabra")
RESULTS = REPO / "data" / "results"


def run_dir(job: str, fold: str, seed: int) -> Path | None:
    id_file = REPO / "logs" / "ckpt_ids" / f"checkpoint_dir_{job}_s{seed}l{seed}_{fold}.txt"
    return REPO / id_file.read_text().strip() if id_file.exists() else None


def r0_problems(path: Path | None, fold: str, n_train_rows: int) -> list[str]:
    if path is None:
        return ["not run"]
    problems = []
    record = json.loads((path / "data_use.json").read_text())
    training = record["training"]
    validation = training["validation"]
    if not validation.get("full_data") or validation.get("backtest_fold_id") != fold:
        problems.append(f"not a full-data run on {fold}: {validation}")
    if training["splits"]["train"]["n_rows"] != n_train_rows:
        problems.append(f"{training['splits']['train']['n_rows']} training rows, fold has {n_train_rows}")
    if record["git"].get("dirty"):
        problems.append(f"dirty commit: {record['git'].get('dirty_files')}")
    if training.get("test_labels_read_during_training") or any(
            e.get("test_labels_read") for e in record.get("evaluations", [])):
        problems.append("2024 yields were read")
    result_path = path / "backtest" / "backtest_result.json"
    if not result_path.exists():
        return problems + ["no backtest_result.json"]
    result = json.loads(result_path.read_text())
    if result["last_epoch"] != max(EPOCHS):
        problems.append(f"last epoch {result['last_epoch']}")
    missing = [e for e in EPOCHS if not (path / "backtest" / f"outer_oof_predictions_epoch_{e:04d}.csv").exists()]
    if missing:
        problems.append(f"epochs not scored: {missing}")
    return problems


def macro_table(per_env: pd.DataFrame) -> pd.DataFrame:
    """Macro env-PCC per (year, subset, model), undefined r counted as 0."""
    return (per_env.assign(pcc=per_env["pcc"].fillna(0.0))
            .groupby(["year", "subset", "model"])["pcc"].mean().unstack("model"))


def paired(per_env: pd.DataFrame, year: int, subset: str, a: str, b: str, n_boot: int, seed: int) -> np.ndarray:
    """Bootstrap draws of macro(a) - macro(b) over the environments of one year and subset.

    The draws depend only on (seed, year, number of environments), so every comparison within
    a fold resamples the same environments.
    """
    part = per_env[(per_env["year"] == year) & (per_env["subset"] == subset)]
    wide = part.pivot(index="Env", columns="model", values="pcc").fillna(0.0)
    d = (wide[a] - wide[b]).to_numpy()
    draws = np.random.default_rng([seed, year, len(d)]).integers(0, len(d), size=(n_boot, len(d)))
    return d[draws].mean(axis=1)


def main() -> None:
    global SEEDS, EPOCHS, FOLDS  # overridden only by the smoke-test options
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", required=True)
    parser.add_argument("--data-dir", default="data/maize_data_2014-2023_vs_2024_v2")
    parser.add_argument("--output-dir")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--folds", nargs="+", default=list(FOLDS), help="smoke tests only")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="smoke tests only")
    parser.add_argument("--epochs", type=int, nargs="+", default=EPOCHS, help="smoke tests only")
    args = parser.parse_args()
    SEEDS, EPOCHS, FOLDS = args.seeds, args.epochs, {f: FOLDS[f] for f in args.folds}
    out = Path(args.output_dir or RESULTS / "forward_runs" / args.job)
    out.mkdir(parents=True, exist_ok=True)
    folds = pd.read_csv(RESULTS / "forward_panel_cv" / "v1" / "folds.csv").set_index("fold_id")
    summary: dict = {"job": args.job, "runs": {}}

    # R0 ------------------------------------------------------------------------------------
    print("== R0 checks ==")
    paths = {}
    for fold in FOLDS:
        for seed in SEEDS:
            path = run_dir(args.job, fold, seed)
            problems = r0_problems(path, fold, int(folds.loc[fold, "n_train_rows"]))
            paths[(fold, seed)] = path
            summary["runs"][f"{fold}_s{seed}"] = {"run": path.name if path else None, "problems": problems}
            print(f"{fold} seed {seed}: {'OK' if not problems else 'PROBLEMS ' + '; '.join(problems)}")
    summary["r0_pass"] = all(not r["problems"] for r in summary["runs"].values())
    write_json(out / "summary.json", summary)
    if not summary["r0_pass"]:
        raise SystemExit("R0 failed: no fold score is read")

    # predictions and per-environment scores ---------------------------------------------------
    rows = load_rows(Path(args.data_dir))
    per_env = []
    for fold, year in FOLDS.items():
        held = rows[rows["year"] == year]
        new = ~held["Hybrid"].isin(set(rows.loc[rows["year"] < year, "Hybrid"])).to_numpy()
        frames = {}
        for seed in SEEDS:
            for epoch in EPOCHS:
                frame = pd.read_csv(paths[(fold, seed)] / "backtest" / f"outer_oof_predictions_epoch_{epoch:04d}.csv")
                if set(frame["row_index"]) != set(held.index):
                    raise SystemExit(f"{fold} seed {seed} epoch {epoch}: predicted rows are not year {year}'s rows")
                if not np.allclose(frame.set_index("row_index").loc[held.index, "Actual"], held["y"]):
                    raise SystemExit(f"{fold}: prediction file yields differ from y_train")
                frames[(seed, epoch)] = frame[["Env", "Hybrid", "Pred"]]
        sets = {f"s{s}_e{e}": [frames[(s, e)]] for s in SEEDS for e in EPOCHS}
        sets["transformer"] = list(frames.values())
        sets.update({f"transformer_s{s}": [frames[(s, e)] for e in EPOCHS] for s in SEEDS})
        sets.update({f"transformer_e{e}": [frames[(s, e)] for s in SEEDS] for e in EPOCHS})
        keyed = held[["Env", "Hybrid"]].reset_index(drop=True)
        preds = {}
        for name, members in sets.items():
            averaged = zscore_average(members)
            preds[name] = keyed.merge(averaged, on=["Env", "Hybrid"], how="left", validate="many_to_one")[
                "Pred"].to_numpy()
        zscore_average(sets["transformer"]).to_csv(out / f"transformer_{fold}.csv.gz", index=False)
        per_env.append(score_fold(year, held.reset_index(drop=True), preds, new))
        print(f"[INFO] {fold}: scored {len(preds)} prediction sets", flush=True)
    per_env = pd.concat(per_env, ignore_index=True)
    per_env.to_csv(out / "per_env_pcc.csv.gz", index=False)

    others = pd.concat([pd.read_csv(RESULTS / "year_ahead_panel" / "v1" / "per_env_pcc.csv.gz"),
                        pd.read_csv(RESULTS / "parabra_year_ahead" / "v1" / "per_env_pcc.csv.gz")])
    others = others[others["year"].isin(FOLDS.values())]
    combined = pd.concat([per_env, others], ignore_index=True)
    macro = macro_table(combined)
    pd.set_option("display.width", 200)

    # R1 ----------------------------------------------------------------------------------
    print("\n== R1: T minus each reference, per fold [95% paired environment bootstrap] ==")
    r1 = {}
    for subset in ("new", "all", "known"):
        for ref in REFERENCES:
            boots, diffs = [], {}
            for fold, year in FOLDS.items():
                b = paired(combined, year, subset, "transformer", ref, args.n_boot, args.seed)
                diffs[fold] = float(macro.loc[(year, subset), "transformer"] - macro.loc[(year, subset), ref])
                boots.append(b)
                r1.setdefault(subset, {}).setdefault(ref, {})[fold] = {
                    "diff": diffs[fold], "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}
            mean_boot = np.mean(boots, axis=0)
            mean = float(np.mean(list(diffs.values())))
            r1[subset][ref]["mean"] = {"diff": mean, "lo": float(np.percentile(mean_boot, 2.5)),
                                       "hi": float(np.percentile(mean_boot, 97.5))}
            print(f"{subset:5s} - {ref:13s} " + "  ".join(
                f"{fold} {v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]"
                for fold, v in r1[subset][ref].items() if fold != "mean")
                  + f"  mean {mean:+.3f} [{r1[subset][ref]['mean']['lo']:+.3f}, {r1[subset][ref]['mean']['hi']:+.3f}]")
    primary = r1["new"]["ridge_het_w1"]
    signs = [primary[f]["diff"] for f in FOLDS]
    if primary["mean"]["diff"] >= MARGIN and sum(d > 0 for d in signs) >= 2:
        read = "the 2024 edge over ridge + het recurs"
    elif primary["mean"]["diff"] <= -MARGIN and sum(d < 0 for d in signs) >= 2:
        read = "reversed: ridge + het beats the transformer on past years"
    else:
        read = "no clear difference from ridge + het on past years"
    summary["r1"] = {"by_subset": r1, "read": read}
    print(f"-> R1 (new hybrids, T - ridge + het, mean {primary['mean']['diff']:+.3f}): {read}")

    # R2 ----------------------------------------------------------------------------------
    print("\n== R2: seed-averaging gain (T minus the mean single-seed average) ==")
    r2 = {}
    for subset in ("new", "all"):
        for fold, year in FOLDS.items():
            single = np.mean([macro.loc[(year, subset), f"transformer_s{s}"] for s in SEEDS])
            r2.setdefault(subset, {})[fold] = float(macro.loc[(year, subset), "transformer"] - single)
        print(f"{subset:5s} " + "  ".join(f"{f} {v:+.3f}" for f, v in r2[subset].items()))
    summary["r2"] = {"gain": r2, "read": "seed-averaging gain recurs" if all(v > 0 for v in r2["new"].values())
                     else "seed-averaging gain does not recur in every fold"}
    print(f"-> R2: {summary['r2']['read']}")

    # R3 ----------------------------------------------------------------------------------
    print("\n== R3: seed-mean single-checkpoint PCC by epoch (new hybrids) ==")
    curve = pd.DataFrame({fold: [np.mean([macro.loc[(year, "new"), f"s{s}_e{e}"] for s in SEEDS]) for e in EPOCHS]
                          for fold, year in FOLDS.items()}, index=EPOCHS)
    curve.to_csv(out / "epoch_curve_new.csv")
    print(curve.round(3).to_string())
    r3 = {}
    for fold, year in FOLDS.items():
        fixed = pd.Series({e: macro.loc[(year, "new"), f"transformer_e{e}"] for e in EPOCHS})
        r3[fold] = {"best_epoch_seed_mean": int(curve[fold].idxmax()), "best_seed_mean": float(curve[fold].max()),
                    "best_fixed_epoch_average": int(fixed.idxmax()),
                    "T_minus_best_fixed_epoch_average": float(macro.loc[(year, "new"), "transformer"] - fixed.max())}
        print(f"{fold}: best epoch (seed mean) {r3[fold]['best_epoch_seed_mean']}; T minus the best fixed-epoch "
              f"seed average (epoch {r3[fold]['best_fixed_epoch_average']}) "
              f"{r3[fold]['T_minus_best_fixed_epoch_average']:+.3f}")
    summary["r3"] = r3

    # R4 ----------------------------------------------------------------------------------
    print("\n== R4: macro env-PCC, T beside the panel and PARaBra ==")
    comparators = [m for m in macro.columns if not m.startswith(("s1_", "s2_", "s3_", "transformer_"))]
    r4 = {}
    for subset in ("new", "all", "known"):
        table = macro.xs(subset, level="subset")[comparators]
        r4[subset] = {}
        for fold, year in FOLDS.items():
            row = table.loc[year]
            r4[subset][fold] = {"transformer": float(row["transformer"]),
                                "rank": int((row > row["transformer"]).sum() + 1), "n_models": int(row.notna().sum()),
                                "best_other": str(row.drop("transformer").idxmax()),
                                "best_other_score": float(row.drop("transformer").max()),
                                **{ref: float(row[ref]) for ref in REFERENCES}}
        print(f"\n{subset}:")
        print(pd.DataFrame(r4[subset]).T.infer_objects().to_string(float_format="%.3f"))
    summary["r4"] = r4
    write_json(out / "summary.json", summary)
    write_json(out / "manifest.json", {"created_utc": utc_now(), "git": git_state(), "invocation": invocation()})
    print(f"\n[INFO] wrote {out}")


if __name__ == "__main__":
    main()
