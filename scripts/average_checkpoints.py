#!/usr/bin/env python3
"""Average a job's fixed-epoch checkpoints over seeds and score the average on 2024 or on the folds.

This is the selection-free read of a recipe: no checkpoint is chosen. Each run (one seed) of a
selection_free.slurm job saves checkpoints at fixed epochs; the prediction is the equal-weight
average of within-environment z-scored predictions over epochs x seeds (default epochs 25-400,
every 25). The average is scored with the shared scorer (utils/scoring.py), next to the
reference baselines, and paired with ridge + het and, if given, with another job's average.

  2024 (each run's predictions from scripts/eval.py, data/results/<run>_epoch_NNNN_scored_predictions.csv):
    python scripts/average_checkpoints.py --job <job> --seeds 1 2 3 4 5 [--control-job <job>]
  year-ahead folds (checkpoints/<run>/backtest/outer_oof_predictions_epoch_NNNN.csv):
    python scripts/average_checkpoints.py --job <job> --folds fwd_2018 fwd_2020 fwd_2022 [--control-job <job>]

On the folds, differences are also averaged over folds: the mean's interval averages each fold's
bootstrap draws. Reading 2024 here is reporting: never use it to choose a recipe.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from utils.provenance import git_state, invocation, utc_now, write_json  # noqa: E402
from utils.scoring import ModelRuns, align_predictions, build_truth, paired_difference, read_id_env, summarize_model  # noqa: E402

RESULTS = REPO / "data" / "results"
EPOCHS = list(range(25, 401, 25))
REFERENCE_DIRS = {"2024": RESULTS / "reference_baselines" / "v1" / "2024",
                  "folds": RESULTS / "reference_baselines" / "forward_panel_v1" / "forward_panel"}
REFERENCE_MODELS = ("ridge_het", "het_only", "ridge")
SUBSETS = ("new", "all", "known")


def run_dir(job: str, seed: int, fold: str | None) -> Path:
    """A run's checkpoint directory, as the launcher recorded it in logs/ckpt_ids."""
    suffix = f"_{fold}" if fold else ""
    # s<seed>l<seed> is the key of runs launched before selection_free.slurm (training seed = LEO seed)
    for key in (f"{job}_s{seed}{suffix}", f"{job}_s{seed}l{seed}{suffix}"):
        id_file = REPO / "logs" / "ckpt_ids" / f"checkpoint_dir_{key}.txt"
        if id_file.exists():
            return REPO / id_file.read_text().strip()
    raise SystemExit(f"job {job}: no checkpoint directory recorded for seed {seed}{' fold ' + fold if fold else ''}")


def prediction_file(run: Path, epoch: int, fold: str | None) -> Path:
    if fold:
        return run / "backtest" / f"outer_oof_predictions_epoch_{epoch:04d}.csv"
    return RESULTS / f"{run.name}_epoch_{epoch:04d}_scored_predictions.csv"


def zscore_average(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Equal-weight average of within-env z-scored predictions, one row per (Env, Hybrid)."""
    parts = []
    for frame in frames:
        pairs = frame.groupby(["Env", "Hybrid"], as_index=False)["Pred"].mean()
        grouped = pairs.groupby("Env")["Pred"]
        pairs["Pred"] = (pairs["Pred"] - grouped.transform("mean")) / grouped.transform("std").replace(0, np.nan)
        parts.append(pairs.set_index(["Env", "Hybrid"])["Pred"].fillna(0.0))
    return pd.concat(parts, axis=1).mean(axis=1).rename("Pred").reset_index()


def truth_rows(data_dir: Path, fold: str | None) -> pd.DataFrame:
    """Observed held-out rows with row_index, Env, Hybrid, Actual and novel_hybrid."""
    if fold is None:
        return build_truth(data_dir / "X_test.csv", data_dir / "y_test.csv", train_x_path=data_dir / "X_train.csv")
    rows = read_id_env(data_dir / "X_train.csv")
    rows["Actual"] = pd.read_csv(data_dir / "y_train.csv")["Yield_Mg_ha"].to_numpy(dtype=float)
    rows["row_index"] = np.arange(len(rows))
    year = rows["Env"].astype(str).str.rsplit("_", n=1).str[1].astype(int)
    held_year = int(fold.rsplit("_", 1)[1])  # year-ahead folds are named fwd_<year>
    held = rows[year == held_year].copy()
    held["novel_hybrid"] = ~held["Hybrid"].isin(set(rows.loc[year < held_year, "Hybrid"]))
    return held.reset_index(drop=True)


def on_rows(truth: pd.DataFrame, averaged: pd.DataFrame) -> pd.DataFrame:
    """Put an (Env, Hybrid) average onto every truth row."""
    frame = truth.merge(averaged, on=["Env", "Hybrid"], how="left", validate="many_to_one")
    if frame["Pred"].isna().any():
        raise SystemExit(f"{int(frame['Pred'].isna().sum())} held-out rows have no averaged prediction")
    return frame


def averages(job: str, seeds: list[int], epochs: list[int], fold: str | None) -> tuple[pd.DataFrame, dict]:
    """The epochs x seeds average, and each seed's own epoch average."""
    frames = {}
    for seed in seeds:
        run = run_dir(job, seed, fold)
        for epoch in epochs:
            path = prediction_file(run, epoch, fold)
            if not path.exists():
                raise SystemExit(f"job {job} seed {seed}: missing {path}")
            frames[(seed, epoch)] = pd.read_csv(path, usecols=["Env", "Hybrid", "Pred"])
    per_seed = {seed: zscore_average([frames[(seed, e)] for e in epochs]) for seed in seeds}
    return zscore_average(list(frames.values())), per_seed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", required=True, help="selection_free.slurm job whose runs are averaged")
    parser.add_argument("--control-job", help="another job averaged the same way, to pair with --job")
    parser.add_argument("--folds", nargs="+", help="year-ahead folds (fwd_<year>); omit to score 2024")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--epochs", type=int, nargs="+", default=EPOCHS)
    parser.add_argument("--data-dir", default="data/maize_data_2014-2023_vs_2024_v2")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    parser.add_argument("--output-dir")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    sets = args.folds or [None]
    name = f"j{args.job}"
    control = f"j{args.control_job}" if args.control_job else None
    out = Path(args.output_dir or RESULTS / "average_checkpoints" /
               (args.job + (f"_vs_{args.control_job}" if args.control_job else "") + ("_folds" if args.folds else "")))
    (out / "averages").mkdir(parents=True, exist_ok=True)
    boot = dict(n_boot=args.n_boot, seed=args.seed)

    scores, paired, draws = [], [], {}
    for fold in sets:
        label = fold or "2024"
        truth = truth_rows(data_dir, fold)
        models: dict[str, pd.DataFrame] = {}
        averaged, per_seed = averages(args.job, args.seeds, args.epochs, fold)
        averaged.to_csv(out / "averages" / f"{label}_{name}.csv.gz", index=False)
        models[name] = on_rows(truth, averaged)
        models.update({f"{name}_s{s}": on_rows(truth, frame) for s, frame in per_seed.items()})
        if control:
            control_avg, _ = averages(args.control_job, args.seeds, args.epochs, fold)
            control_avg.to_csv(out / "averages" / f"{label}_{control}.csv.gz", index=False)
            models[control] = on_rows(truth, control_avg)
        for ref in REFERENCE_MODELS:
            file = pd.read_csv(REFERENCE_DIRS["folds" if fold else "2024"] / f"{ref}.csv.gz")
            if fold:
                file = file[file["fold_id"] == fold].drop(columns="fold_id")
            models[ref] = align_predictions(truth, file, source=f"{ref} ({label})")

        runs = {m: ModelRuns(m, [frame], [m], rank_only=True) for m, frame in models.items()}
        pairs = [(name, "ridge_het")] + ([(name, control), (control, "ridge_het")] if control else [])
        for subset in SUBSETS:
            mask = None if subset == "all" else truth["novel_hybrid"].astype(bool) == (subset == "new")
            for model in runs.values():
                summary, _ = summarize_model(model, subset=mask, **boot)
                scores.append({"set": label, "subset": subset, **summary})
            for a, b in pairs:
                result, samples = paired_difference(runs[a], runs[b], subset=mask, return_samples=True, **boot)
                paired.append({"set": label, "subset": subset, **result})
                draws[(label, subset, a, b)] = samples
        print(f"[INFO] {label}: {len(truth):,} held-out rows, {truth['Env'].nunique()} envs", flush=True)

    if args.folds:  # mean over folds, its interval from the per-fold draws averaged draw by draw
        for subset in SUBSETS:
            for a, b in pairs:
                rows = [p for p in paired if p["subset"] == subset and p["model"] == a and p["reference"] == b]
                mean_draws = np.mean([draws[(f, subset, a, b)] for f in args.folds], axis=0)
                paired.append({"set": "fold_mean", "subset": subset, "model": a, "reference": b,
                               "diff": float(np.mean([r["diff"] for r in rows])),
                               "diff_lo": float(np.percentile(mean_draws, 2.5)),
                               "diff_hi": float(np.percentile(mean_draws, 97.5)),
                               "folds_model_better": int(sum(r["diff"] > 0 for r in rows))})

    scores, paired = pd.DataFrame(scores), pd.DataFrame(paired)
    scores.to_csv(out / "scores.csv", index=False)
    paired.to_csv(out / "paired.csv", index=False)
    write_json(out / "manifest.json", {
        "created_utc": utc_now(), "git": git_state(), "invocation": invocation(),
        "job": args.job, "control_job": args.control_job, "seeds": args.seeds, "epochs": args.epochs,
        "sets": [s or "2024" for s in sets],
        "runs": {f"{job}_s{seed}{'_' + f if f else ''}": run_dir(job, seed, f).name
                 for job in filter(None, (args.job, args.control_job)) for seed in args.seeds for f in sets},
    })

    pd.set_option("display.width", 200)
    print("\n== macro env-PCC [95% environment bootstrap] ==")
    view = scores.assign(score=scores.apply(
        lambda r: f"{r.env_pcc:.3f} [{r.env_pcc_lo:.3f}, {r.env_pcc_hi:.3f}]", axis=1))
    print(view.pivot_table(index=["set", "model"], columns="subset", values="score", aggfunc="first")
          [list(SUBSETS)].to_string())
    print("\n== paired differences [95% environment bootstrap] ==")
    paired["read"] = paired.apply(lambda r: f"{r['diff']:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}]", axis=1)
    print(paired.pivot_table(index=["model", "reference", "set"], columns="subset", values="read", aggfunc="first")
          [list(SUBSETS)].to_string())
    print(f"\n[INFO] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
