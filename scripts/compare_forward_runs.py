#!/usr/bin/env python3
"""Pre-registered comparison of the Wide & Deep runs with the frozen recipe on the year-ahead folds.

DEVELOPMENT_PLAN.md, 2026-12-16, "Wide & Deep additive marker path on the year-ahead folds".
W is the treatment's checkpoint-and-seed average (within-environment z-scores of epochs 25-400 x
seeds 1-3) and T the same average for the control job 6180656. Both are scored as the panel is
(score_fold), so their per-environment scores pair.

  R0  the treatment's runs pass the fold-run checks (analyze_forward_runs.r0_problems).
  W1  primary: W minus T on new hybrids per fold, with a paired environment bootstrap.
  W2  within-family PCC as in the 2026-12-16 diagnostic, for W, T, ridge and ridge + het.
  W3  guard: W minus T on known hybrids.
  W4  W minus ridge + het on new hybrids.
  W5  descriptive: the wide path alone (additive codes times its learned weights), averaged as W.

    python scripts/compare_forward_runs.py --job <treatment job> [--rerun FOLD:SEED:JOB ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import scripts.analyze_forward_runs as fold_runs  # noqa: E402
from scripts.analyze_forward_runs import MARGIN, macro_table, paired, r0_problems, run_dir  # noqa: E402
from scripts.analyze_full_data import zscore_average  # noqa: E402
from scripts.diagnose_tester_families import MIN_FAMILY, cells, within_family  # noqa: E402
from scripts.year_ahead_panel import load_history, score_fold  # noqa: E402
from utils.provenance import git_state, invocation, utc_now, write_json  # noqa: E402

CONTROL_JOB = "6180656"
RESULTS = REPO / "data" / "results"
MODELS = {"wide_deep": "W", "transformer": "T", "wide_path": "wide path alone"}


def outer_frames(path: Path, held: pd.DataFrame, epochs, label: str) -> list[pd.DataFrame]:
    """The fixed-epoch outer predictions of one run, checked against the fold's rows and yields."""
    frames = []
    for epoch in epochs:
        frame = pd.read_csv(path / "backtest" / f"outer_oof_predictions_epoch_{epoch:04d}.csv")
        if set(frame["row_index"]) != set(held.index):
            raise SystemExit(f"{label} epoch {epoch}: predicted rows are not the fold year's rows")
        if not np.allclose(frame.set_index("row_index").loc[held.index, "Actual"], held["y"]):
            raise SystemExit(f"{label} epoch {epoch}: prediction file yields differ from y_train")
        frames.append(frame[["Env", "Hybrid", "Pred"]])
    return frames


def wide_path_frames(path: Path, keys: pd.DataFrame, codes: pd.DataFrame, epochs, label: str) -> list[pd.DataFrame]:
    """Each checkpoint's wide path alone on the fold's (Env, Hybrid) cells."""
    frames = []
    for epoch in epochs:
        state = torch.load(path / f"epoch_{epoch:04d}.pt", map_location="cpu", weights_only=False)["model"]
        if "wide_weight" not in state:
            raise SystemExit(f"{label} epoch {epoch}: checkpoint has no wide path")
        weight = state["wide_weight"].float().numpy().ravel()
        if weight.size != codes.shape[1]:
            raise SystemExit(f"{label}: wide path has {weight.size} weights for {codes.shape[1]} markers")
        frames.append(keys.assign(Pred=codes.loc[keys["Hybrid"]].to_numpy() @ weight))
    return frames


def read_rule(diffs: dict, mean: float, ahead: str, behind: str, level: str) -> str:
    signs = list(diffs.values())
    if mean >= MARGIN and sum(d > 0 for d in signs) >= 2:
        return ahead
    if mean <= -MARGIN and sum(d < 0 for d in signs) >= 2:
        return behind
    return level


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", required=True, help="treatment job (paper_2024_cells.slurm)")
    parser.add_argument("--control-job", default=CONTROL_JOB)
    parser.add_argument("--rerun", nargs="+", default=[], metavar="FOLD:SEED:JOB",
                        help="treatment cells that were rerun in another job after an infrastructure failure")
    parser.add_argument("--data-dir", default="data/maize_data_2014-2023_vs_2024_v2")
    parser.add_argument("--output-dir")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--folds", nargs="+", default=list(fold_runs.FOLDS), help="smoke tests only")
    parser.add_argument("--seeds", type=int, nargs="+", default=fold_runs.SEEDS, help="smoke tests only")
    parser.add_argument("--epochs", type=int, nargs="+", default=fold_runs.EPOCHS, help="smoke tests only")
    args = parser.parse_args()
    folds = {f: fold_runs.FOLDS[f] for f in args.folds}
    fold_runs.EPOCHS = args.epochs  # r0_problems checks the last epoch against this list
    out = Path(args.output_dir or RESULTS / "forward_runs" / f"{args.job}_vs_{args.control_job}")
    out.mkdir(parents=True, exist_ok=True)
    fold_table = pd.read_csv(RESULTS / "forward_panel_cv" / "v1" / "folds.csv").set_index("fold_id")
    reruns = {(fold, int(seed)): job for fold, seed, job in (r.split(":") for r in args.rerun)}
    summary: dict = {"job": args.job, "control_job": args.control_job, "runs": {},
                     "reruns": {f"{fold}_s{seed}": job for (fold, seed), job in reruns.items()}}

    def treated_dir(fold: str, seed: int) -> Path | None:
        return run_dir(reruns.get((fold, seed), args.job), fold, seed)

    print("== R0 checks (treatment runs) ==")
    for fold in folds:
        for seed in args.seeds:
            problems = r0_problems(treated_dir(fold, seed), fold, int(fold_table.loc[fold, "n_train_rows"]))
            summary["runs"][f"{fold}_s{seed}"] = problems
            print(f"{fold} seed {seed}: {'OK' if not problems else 'PROBLEMS ' + '; '.join(problems)}")
    summary["r0_pass"] = all(not p for p in summary["runs"].values())
    write_json(out / "summary.json", summary)
    if not summary["r0_pass"]:
        raise SystemExit("R0 failed: no fold score is read")

    rows, names, M, _ = load_history(Path(args.data_dir))
    codes = pd.DataFrame(np.rint(2.0 * M) - 1.0, index=names)
    per_env, pairs_by_fold = [], {}
    for fold, year in folds.items():
        held = rows[rows["year"] == year]
        new = ~held["Hybrid"].isin(set(rows.loc[rows["year"] < year, "Hybrid"])).to_numpy()
        keys = held[["Env", "Hybrid"]].drop_duplicates().reset_index(drop=True)
        sets = {"wide_deep": [], "transformer": [], "wide_path": []}
        for seed in args.seeds:
            treated, control = treated_dir(fold, seed), run_dir(args.control_job, fold, seed)
            if control is None:
                raise SystemExit(f"control job {args.control_job} has no run for {fold} seed {seed}")
            sets["wide_deep"] += outer_frames(treated, held, args.epochs, f"{fold} s{seed} treatment")
            sets["transformer"] += outer_frames(control, held, args.epochs, f"{fold} s{seed} control")
            sets["wide_path"] += wide_path_frames(treated, keys, codes, args.epochs, f"{fold} s{seed}")
        keyed = held[["Env", "Hybrid"]].reset_index(drop=True)
        preds = {name: keyed.merge(zscore_average(members), on=["Env", "Hybrid"], how="left",
                                   validate="many_to_one")["Pred"].to_numpy() for name, members in sets.items()}
        per_env.append(score_fold(year, held.reset_index(drop=True), preds, new))
        pairs_by_fold[fold] = cells(held.reset_index(drop=True).assign(**preds)[new], ["y", *MODELS])
        print(f"[INFO] {fold}: scored {len(preds)} prediction sets", flush=True)
    per_env = pd.concat(per_env, ignore_index=True)
    per_env.to_csv(out / "per_env_pcc.csv.gz", index=False)
    panel = pd.read_csv(RESULTS / "year_ahead_panel" / "v1" / "per_env_pcc.csv.gz")
    combined = pd.concat([per_env, panel[panel["year"].isin(folds.values())]], ignore_index=True)
    macro = macro_table(combined)
    pd.set_option("display.width", 200)

    def compare(subset: str, a: str, b: str) -> dict:
        result, boots = {}, []
        for fold, year in folds.items():
            draws = paired(combined, year, subset, a, b, args.n_boot, args.seed)
            boots.append(draws)
            result[fold] = {"diff": float(macro.loc[(year, subset), a] - macro.loc[(year, subset), b]),
                            "lo": float(np.percentile(draws, 2.5)), "hi": float(np.percentile(draws, 97.5))}
        mean_boot = np.mean(boots, axis=0)
        result["mean"] = {"diff": float(np.mean([result[f]["diff"] for f in folds])),
                          "lo": float(np.percentile(mean_boot, 2.5)), "hi": float(np.percentile(mean_boot, 97.5))}
        print(f"{subset:5s} {a} - {b}: " + "  ".join(
            f"{k} {v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for k, v in result.items()))
        return result

    print("\n== W1 (primary), W3 (guard), W4: paired differences [95% environment bootstrap] ==")
    w1, w3, w4 = compare("new", "wide_deep", "transformer"), compare("known", "wide_deep", "transformer"), \
        compare("new", "wide_deep", "ridge_het_w1")
    compare("all", "wide_deep", "transformer")
    diffs = {f: w1[f]["diff"] for f in folds}
    summary["w1"] = {**w1, "read": read_rule(diffs, w1["mean"]["diff"], "the wide path helps on new hybrids",
                                             "the wide path hurts on new hybrids", "no clear difference from T")}
    summary["w3"] = {**w3, "read": "known-hybrid accuracy drops" if w3["mean"]["diff"] < -MARGIN
                     else "known-hybrid accuracy holds"}
    summary["w4"] = {**w4, "read": read_rule({f: w4[f]["diff"] for f in folds}, w4["mean"]["diff"],
                                             "W ahead of ridge + het", "W behind ridge + het",
                                             "no clear difference from ridge + het")}
    for key in ("w1", "w3", "w4"):
        print(f"-> {key.upper()}: {summary[key]['read']}")

    print("\n== W2: within-family PCC among new hybrids (families >= %d) ==" % MIN_FAMILY)
    reference = pd.read_csv(RESULTS / "tester_family_diagnostic" / "v1" / "within_family.csv")
    tables = []
    for fold, pairs in pairs_by_fold.items():
        sizes = pairs.groupby("tester")["Hybrid"].nunique()
        families = sorted(sizes[sizes >= MIN_FAMILY].index)
        for name in MODELS:
            tables.append(within_family(pairs, families, name).assign(fold=fold, model=name))
        ref = reference[(reference["fold"] == fold) & reference["model"].isin(["ridge", "ridge_het", "transformer"])]
        tables.append(ref[["tester", "n_hybrids", "n_envs", "pcc", "fold", "model"]].replace(
            {"model": {"transformer": "T_in_diagnostic"}}))
    w2 = pd.concat(tables, ignore_index=True)
    w2.to_csv(out / "within_family.csv", index=False)
    full_run = args.seeds == fold_runs.SEEDS and args.epochs == list(range(25, 401, 25))
    check = w2.pivot_table(index=["fold", "tester"], columns="model", values="pcc")
    gap = float((check["transformer"] - check["T_in_diagnostic"]).abs().max())
    print(f"[CHECK] T within-family vs the diagnostic's: max |diff| {gap:.2e}"
          + ("" if full_run else " (smoke: different seeds/epochs, not expected to match)"))
    if full_run and gap > 1e-6:
        raise SystemExit("recomputed T does not match the 2026-12-16 diagnostic")
    w2 = w2[w2["model"] != "T_in_diagnostic"]
    print(w2.pivot_table(index=["fold", "tester", "n_hybrids"], columns="model", values="pcc").round(3).to_string())
    weighted = w2.groupby(["fold", "model"]).apply(
        lambda g: float(np.average(g["pcc"], weights=g["n_hybrids"])), include_groups=False).unstack()
    print("\nhybrid-weighted:")
    print(weighted.round(3).to_string())
    summary["w2"] = weighted.to_dict()

    print("\n== W5: the wide path alone (descriptive) ==")
    for subset in ("new", "all", "known"):
        row = macro.xs(subset, level="subset")
        print(f"{subset:5s} " + "  ".join(
            f"{fold} wide path {row.loc[year, 'wide_path']:.3f} / ridge {row.loc[year, 'ridge_l1']:.3f}"
            for fold, year in folds.items()))
    summary["w5"] = {subset: {fold: float(macro.loc[(year, subset), "wide_path"]) for fold, year in folds.items()}
                     for subset in ("new", "all", "known")}

    write_json(out / "summary.json", summary)
    write_json(out / "manifest.json", {"created_utc": utc_now(), "git": git_state(), "invocation": invocation()})
    print(f"\n[INFO] wrote {out}")


if __name__ == "__main__":
    main()
