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
bootstrap draws. The original score intervals condition on the trained ensemble.
--incumbent-jobs adds seed-resampled ensemble comparisons and fixed candidate weights.
Choices guided by 2024 are retrospective development and must be disclosed.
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

from utils.data_integrity import split_hybrid_parents  # noqa: E402
from utils.provenance import git_state, invocation, utc_now, write_json  # noqa: E402
from utils.scoring import (ModelRuns, align_predictions, bootstrap_means, build_truth, env_seed_matrix,
                           paired_difference, read_id_env,
                           summarize_model, per_env_table, macro_mean)  # noqa: E402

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


def raw_fold_mse(truth, fold, jobs, seeds, rng, n_boot):
    """Compare raw epoch-400 yields with shared environment and independent seed draws."""
    envs = sorted(truth.Env.unique())
    draws = rng.integers(len(envs), size=(n_boot, len(envs)))
    points, samples = [], []
    for job in jobs:
        tables = []
        for seed in seeds:
            path = prediction_file(run_dir(job, seed, fold), 400, fold)
            frame = align_predictions(truth, pd.read_csv(path), source=str(path))
            tables.append(per_env_table(frame))
        matrix = env_seed_matrix(tables, "mse", envs)
        if not np.isfinite(matrix).all():
            raise ValueError(f"{job}/{fold}: incomplete raw MSE")
        points.append(matrix.mean())
        samples.append(bootstrap_means(matrix, draws, rng, "drop"))
    return points, samples[0] - samples[1]


def _ensemble_panels(pairs, x):
    """Keep the registered scores first so their bootstrap draws stay unchanged."""
    new = pairs.novel_hybrid.to_numpy(dtype=bool)
    yield "all", pairs, x
    yield "new", pairs.loc[new], x[new]
    yield "known", pairs.loc[~new], x[~new]

    # Centering commutes with blending once the full-environment weights are fixed.
    novel = pairs.loc[new].copy()
    _, tester = split_hybrid_parents(novel.Hybrid)
    groups = [novel.Env, tester]
    predictions = pd.DataFrame(x[new], index=novel.index)
    novel["Actual"] -= novel.groupby(groups).Actual.transform("mean")
    predictions -= predictions.groupby(groups).transform("mean")
    yield "new_within_tester", novel, predictions.to_numpy()


def ensemble_comparison(truth, recipes, candidate, control, matched_seeds, incumbents, *,
                        weights=(0., .1, .25, .5), n_boot=10_000, seed=0):
    """Recompute rank ensembles after resampling recipe seeds and environments.

    Exact centered prediction moments avoid materializing one prediction vector
    per bootstrap draw. Normalizations always use each full environment, even
    when the score uses only new or known hybrids.
    """
    pairs = truth.groupby(["Env", "Hybrid"], as_index=False).agg(
        Actual=("Actual", "mean"), novel_hybrid=("novel_hybrid", "first"))
    index = pd.MultiIndex.from_frame(pairs[["Env", "Hybrid"]])
    columns, offsets, recipe_seeds = [], {}, {}
    rng = np.random.default_rng(seed)
    for name, frames in recipes.items():
        recipe_seeds[name] = list(frames)
        offsets[name] = list(range(len(columns), len(columns) + len(frames)))
        for frame in frames.values():
            values = frame.groupby(["Env", "Hybrid"]).Pred.mean().reindex(index).to_numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"{name}: incomplete or nonfinite seed-average predictions")
            columns.append(values)
    x = np.column_stack(columns)
    environments = sorted(pairs.Env.unique())
    n_features, n_draws = x.shape[1], n_boot + 1

    def seed_weights(indices):
        n = len(indices)
        picks = rng.integers(0, n, size=(n_boot, n))
        counts = np.stack([(picks == j).sum(axis=1) for j in range(n)], axis=1) / n
        result = np.zeros((n_draws, n_features))
        result[:, indices] = np.vstack([np.full(n, 1 / n), counts])
        return result

    draws = {name: seed_weights(indices) for name, indices in offsets.items()}
    matched_indices = [offsets[control][recipe_seeds[control].index(s)] for s in matched_seeds]
    matched = seed_weights(matched_indices)
    names = [candidate, "matched_control", "incumbent", *[f"blend_w{w:g}" for w in weights]]
    coefficients = {name: np.zeros((n_draws, len(environments), n_features)) for name in names}
    for e, env in enumerate(environments):
        values = x[pairs.Env.eq(env).to_numpy()]
        covariance = np.cov(values, rowvar=False, ddof=1)

        def sd(w):
            return np.sqrt(np.maximum(np.einsum('di,ij,dj->d', w, covariance, w, optimize=True), 1e-30))

        incumbent = sum(draws[name] / sd(draws[name])[:, None] for name in incumbents) / len(incumbents)
        coefficients[candidate][:, e] = draws[candidate]
        coefficients["matched_control"][:, e] = matched
        coefficients["incumbent"][:, e] = incumbent
        for weight in weights:
            coefficients[f"blend_w{weight:g}"][:, e] = (
                (1 - weight) * incumbent / sd(incumbent)[:, None]
                + weight * draws[candidate] / sd(draws[candidate])[:, None])

    scores, differences, details = [], [], []
    max_error = 0.
    for subset, panel, values in _ensemble_panels(pairs, x):
        included, covariances, cov_y, var_y = [], [], [], []
        for e, env in enumerate(environments):
            selected = panel.Env.eq(env).to_numpy()
            if not selected.any():
                continue
            a, y = values[selected], panel.Actual.to_numpy()[selected]
            a, y = a - a.mean(axis=0), y - y.mean()
            included.append(e)
            covariances.append(a.T @ a / len(y))
            cov_y.append(a.T @ y / len(y))
            var_y.append(np.mean(y * y))
        covariances, cov_y, var_y = np.stack(covariances), np.stack(cov_y), np.asarray(var_y)
        env_draws = rng.integers(0, len(included), size=(n_boot, len(included)))
        summaries = {}
        for name, full in coefficients.items():
            w = full[:, included]
            numerator = np.einsum('dek,ek->de', w, cov_y, optimize=True)
            variance = np.einsum('dek,ekl,del->de', w, covariances, w, optimize=True)
            r = numerator / np.sqrt(np.maximum(variance * var_y[None, :], 1e-30))
            samples = r[1:][np.arange(n_boot)[:, None], env_draws].mean(axis=1)
            point = float(r[0].mean())
            summaries[name] = point, samples
            scores.append({"model": name, "subset": subset, "env_pcc": point,
                           "bootstrap_sd": float(samples.std(ddof=1)),
                           "lo": float(np.quantile(samples, .025)), "hi": float(np.quantile(samples, .975))})
            predictions = np.empty(len(panel))
            for e, env in enumerate(environments):
                take = panel.Env.eq(env).to_numpy()
                predictions[take] = values[take] @ full[0, e]
            direct = macro_mean(per_env_table(panel.assign(Pred=predictions), rank_only=True).pcc.to_numpy())
            max_error = max(max_error, abs(direct - point))
            if abs(direct - point) > 1e-10:
                raise RuntimeError(f"{name}/{subset}: ensemble moments disagree with shared scorer")
            details.extend({"model": name, "subset": subset, "Env": environments[e], "pcc": float(value)}
                           for e, value in zip(included, r[0]))
        comparisons = [(candidate, "matched_control"), (candidate, "incumbent")]
        comparisons += [(f"blend_w{w:g}", "incumbent") for w in weights]
        for name, reference in comparisons:
            value, samples = summaries[name]
            ref_value, ref_samples = summaries[reference]
            delta = samples - ref_samples
            differences.append({"model": name, "reference": reference, "subset": subset,
                                "difference": value - ref_value, "bootstrap_sd": float(delta.std(ddof=1)),
                                "lo": float(np.quantile(delta, .025)), "hi": float(np.quantile(delta, .975))})
    return pd.DataFrame(scores), pd.DataFrame(differences), pd.DataFrame(details), max_error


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
    parser.add_argument("--incumbent-jobs", nargs="+",
                        help="Also recompute an equal-weight blend of these recipe ensembles with seed uncertainty.")
    parser.add_argument("--incumbent-seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--candidate-weights", type=float, nargs="+", default=[0., .1, .25, .5])
    args = parser.parse_args(argv)
    if args.incumbent_jobs and (args.folds or not args.control_job or args.job in args.incumbent_jobs):
        parser.error("--incumbent-jobs requires 2024 scoring, --control-job, and a separate candidate")
    if any(not 0 <= w <= 1 for w in args.candidate_weights):
        parser.error("candidate weights must be between zero and one")

    data_dir = Path(args.data_dir)
    sets = args.folds or [None]
    name = f"j{args.job}"
    control = f"j{args.control_job}" if args.control_job else None
    out = Path(args.output_dir or RESULTS / "average_checkpoints" /
               (args.job + (f"_vs_{args.control_job}" if args.control_job else "") + ("_folds" if args.folds else "")))
    (out / "averages").mkdir(parents=True, exist_ok=True)
    boot = dict(n_boot=args.n_boot, seed=args.seed)

    scores, paired, draws = [], [], {}
    mse_points, mse_draws = [], []
    rng = np.random.default_rng(args.seed)
    for fold in sets:
        label = fold or "2024"
        truth = truth_rows(data_dir, fold)
        if fold and args.control_job and 400 in args.epochs:
            points, samples = raw_fold_mse(truth, fold, (args.job, args.control_job), args.seeds, rng, args.n_boot)
            mse_points.append(points)
            mse_draws.append(samples)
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

    if mse_points:
        mse_points.append(np.mean(mse_points, axis=0))
        mse_draws.append(np.mean(mse_draws, axis=0))
        rows = []
        for label, (model, ref), samples in zip([*sets, "fold_mean"], mse_points, mse_draws):
            lo, hi = np.quantile(samples, [.025, .975])
            rows.append(dict(set=label, model_mse=model, control_mse=ref, diff=model-ref,
                             bootstrap_sd=samples.std(ddof=1), lo=lo, hi=hi))
        result = pd.DataFrame(rows)
        result.to_csv(out / "raw_epoch400_mse.csv", index=False)
        print("\n== raw epoch-400 macro env-MSE ==\n", result.to_string(index=False))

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

    if args.incumbent_jobs:
        truth = truth_rows(data_dir, None)
        recipes = {args.job: averages(args.job, args.seeds, args.epochs, None)[1]}
        for job in dict.fromkeys([args.control_job, *args.incumbent_jobs]):
            seeds = list(dict.fromkeys([*args.incumbent_seeds, *args.seeds]))
            recipes[job] = averages(job, seeds, args.epochs, None)[1]
        for job, frames in recipes.items():
            for seed, frame in frames.items():
                frame.to_csv(out / "averages" / f"2024_j{job}_s{seed}.csv.gz", index=False)
        ensemble_scores, ensemble_paired, per_env, error = ensemble_comparison(
            truth, recipes, args.job, args.control_job, args.seeds, args.incumbent_jobs,
            weights=args.candidate_weights, n_boot=args.n_boot, seed=args.seed)
        ensemble_scores.to_csv(out / "ensemble_env_seed_scores.csv", index=False)
        for model, legacy in ((args.job, name), ("matched_control", control)):
            for subset in SUBSETS:
                old = scores.loc[scores.model.eq(legacy) & scores.subset.eq(subset), "env_pcc"].iloc[0]
                new = ensemble_scores.loc[ensemble_scores.model.eq(model) & ensemble_scores.subset.eq(subset), "env_pcc"].iloc[0]
                if abs(old - new) > 1e-10:
                    raise RuntimeError(f"{model}/{subset}: fixed checkpoint averages disagree")
        ensemble_paired.to_csv(out / "ensemble_env_seed_paired.csv", index=False)
        per_env.to_csv(out / "ensemble_per_env.csv", index=False)
        validation, raw_scores = [], []
        for job in (args.job, args.control_job):
            raw = []
            for seed in args.seeds:
                for epoch in args.epochs:
                    path = prediction_file(run_dir(job, seed, None), epoch, None)
                    frame = align_predictions(truth, pd.read_csv(path), source=str(path))
                    validation.append({"job": job, "seed": seed, "epoch": epoch, "rows": len(frame),
                                       "finite": bool(np.isfinite(frame.Pred).all())})
                    if epoch == 400:
                        raw.append(frame)
            if raw:
                result, _ = summarize_model(ModelRuns(f"j{job}", raw, list(map(str, args.seeds))), **boot)
                result["env_mse_seed_sd"] = float(np.std([per_env_table(f).mse.mean() for f in raw], ddof=1))
                raw_scores.append(result)
        pd.DataFrame(validation).to_csv(out / "prediction_validation.csv", index=False)
        pd.DataFrame(raw_scores).to_csv(out / "raw_epoch400_scores.csv", index=False)
        all_rows = ensemble_paired[ensemble_paired.subset.eq("all")]
        standalone = all_rows[all_rows.model.eq(args.job) & all_rows.reference.eq("incumbent")].iloc[0]
        matched = all_rows[all_rows.model.eq(args.job) & all_rows.reference.eq("matched_control")].iloc[0]
        positive = all_rows[all_rows.model.isin([f"blend_w{w:g}" for w in args.candidate_weights if w > 0])]
        keep = bool((standalone.difference >= .003 and standalone.lo > 0)
                    or ((positive.difference >= .003) & (positive.lo > 0)).any())
        cut = bool(matched.difference < 0 and positive.difference.le(0).all())
        disposition = "KEEP" if keep else "CUT" if cut else "ITERATE"
        write_json(out / "ensemble_bootstrap_manifest.json", {
            "created_utc": utc_now(), "candidate": args.job, "control": args.control_job,
            "incumbents": args.incumbent_jobs, "candidate_seeds": args.seeds,
            "incumbent_seeds": args.incumbent_seeds, "epochs": args.epochs,
            "candidate_weights": args.candidate_weights, "n_boot": args.n_boot, "seed": args.seed,
            "bootstrap": "shared environment draws; independently resampled training seeds within recipes; "
                         "recompute every recipe and incumbent normalization from exact centered moments",
            "matched_control": "candidate seeds only; independently resampled from incumbent-control seed draws",
            "new_within_tester": "diagnostic only, centering new-hybrid yields and predictions by environment and tester",
            "shared_scorer_max_error": error, "rank_only": True, "disposition": disposition,
            "keep_rule": "all-row increment over incumbent >=0.003 with positive paired 95% interval, standalone or ensemble",
            "calibration": "raw epoch-400 descriptive check only; rank-normalized ensemble has no yield-scale MSE",
            "limits": "retrospective 2024 development; conditional on objective/weight search, not selection adjusted",
        })
        print("\n== seed-inclusive ensemble differences ==")
        print(ensemble_paired.to_string(index=False))
        print(f"[DISPOSITION] {disposition} for ranking study; calibration assessed separately")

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
