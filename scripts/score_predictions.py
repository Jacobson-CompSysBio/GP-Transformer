#!/usr/bin/env python3
"""Score saved 2024 predictions from any model on the same rows, with intervals.

Every model in the paper's 2024 table goes through this one scorer: the same 9,486
observed rows, the same macro env-PCC and env-MSE (utils/scoring.py), the same
undefined-environment policy, and an environment (x seed) bootstrap interval.

  python scripts/score_predictions.py --output-dir data/results/paper_eval/2024_v1 \\
      --model transformer 'checkpoints/<recipe>_s*/..._scored_predictions.csv' \\
      --model gblup_collab data/results/ensemble_best_gblup_irf_joined_scored.csv \\
      --pred-column gblup_collab=pred_gblup \\
      --model ridge_het data/results/reference_baselines/v1/2024/ridge_het.csv.gz \\
      --rank-only ridge_het --reference ridge_het

A model with several files (or a glob) is treated as seeds of one model. Files may
be in eval.py's *_scored_predictions.csv format, the submission format (Env, Hybrid,
Yield_Mg_ha), or any CSV with row_index or (Env, Hybrid) plus a prediction column.
Observed yields always come from y_test.csv; a file carrying its own yields must
agree with them. --rank-only marks models whose predictions are not on the yield
scale (z-score blends, scaled transformer outputs): their MSE is left blank.

This reads the 2024 labels. Any choices guided by these outputs are retrospective
development decisions, and must be disclosed as such.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.provenance import file_record, git_state, invocation, utc_now, write_json  # noqa: E402
from utils.diagnostics import diagnostic_metrics, interaction_design, interaction_contrasts, summarize_interactions  # noqa: E402
from utils.scoring import (  # noqa: E402
    UNDEFINED_POLICIES,
    ModelRuns,
    align_predictions,
    build_truth,
    paired_difference,
    read_id_env,
    summarize_model,
)

SUBSETS = ("all", "new", "known")


def expand(patterns: list[str]) -> list[str]:
    paths: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern)) if any(ch in pattern for ch in "*?[") else [pattern]
        if not matches:
            raise FileNotFoundError(f"no files match {pattern!r}")
        paths.extend(matches)
    return paths


def parse_mapping(items: list[str] | None, flag: str) -> dict[str, str]:
    mapping = {}
    for item in items or []:
        name, sep, value = item.partition("=")
        if not sep or not name or not value:
            raise ValueError(f"{flag} expects NAME=VALUE, got {item!r}")
        mapping[name] = value
    return mapping


def subset_masks(truth: pd.DataFrame, names: list[str]) -> dict[str, pd.Series | None]:
    masks: dict[str, pd.Series | None] = {}
    for name in names:
        if name == "all":
            masks[name] = None
        elif name in ("new", "known"):
            if "novel_hybrid" not in truth.columns:
                raise ValueError("truth has no novel_hybrid column")
            novel = truth["novel_hybrid"].astype(bool)
            masks[name] = novel if name == "new" else ~novel
        else:
            raise ValueError(f"unknown subset {name!r}; choose from {SUBSETS}")
    return masks


def load_models(args, truth: pd.DataFrame) -> list[ModelRuns]:
    pred_columns = parse_mapping(args.pred_column, "--pred-column")
    rank_only = set(args.rank_only or [])
    names = [spec[0] for spec in args.model]
    if len(set(names)) != len(names):
        raise ValueError("model names must be unique")
    unknown = (set(pred_columns) | rank_only | set(args.reference or [])) - set(names)
    if unknown:
        raise ValueError(f"options name models that were not given with --model: {sorted(unknown)}")
    models = []
    for name, *patterns in args.model:
        if not patterns:
            raise ValueError(f"--model {name} needs at least one file")
        paths = expand(patterns)
        runs = [align_predictions(truth, pd.read_csv(path), pred_column=pred_columns.get(name), source=path)
                for path in paths]
        models.append(ModelRuns(name=name, runs=runs, sources=paths, rank_only=name in rank_only))
        print(f"[INFO] {name}: {len(paths)} file(s)")
    return models


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/maize_data_2014-2023_vs_2024_v2")
    parser.add_argument("--model", nargs="+", action="append", required=True, metavar=("NAME", "PATH"),
                        help="Model name followed by one or more prediction files or globs (seeds).")
    parser.add_argument("--pred-column", action="append", metavar="NAME=COLUMN",
                        help="Prediction column for a model whose file has several.")
    parser.add_argument("--rank-only", action="append", metavar="NAME",
                        help="Model whose predictions are not on the yield scale; MSE is not reported.")
    parser.add_argument("--reference", action="append", metavar="NAME",
                        help="Report every other model's paired difference from this one.")
    parser.add_argument("--subsets", default="all,new,known", help=f"Comma list from {SUBSETS}.")
    parser.add_argument("--undefined", choices=UNDEFINED_POLICIES, default="zero")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--level", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--diagnostics", action="store_true",
                        help="Also report per-file family decomposition and genetic-novelty diagnostics.")
    parser.add_argument("--interactions", action="store_true",
                        help="Test observed two-hybrid/two-environment contrasts, resampling entities and seeds.")
    args = parser.parse_args(argv)
    if args.diagnostics and args.undefined != "zero":
        parser.error("--diagnostics requires --undefined zero for consistent environment coverage")

    data = Path(args.data_dir)
    truth = build_truth(data / "X_test.csv", data / "y_test.csv", train_x_path=data / "X_train.csv")
    print(f"[INFO] truth: {len(truth):,} observed rows, {truth['Env'].nunique()} envs, "
          f"{int(truth['novel_hybrid'].sum()):,} rows of new hybrids")
    models = load_models(args, truth)
    masks = subset_masks(truth, [s.strip() for s in args.subsets.split(",") if s.strip()])
    common = dict(undefined=args.undefined, n_boot=args.n_boot, level=args.level, seed=args.seed)

    scores, per_env, paired = [], [], []
    for subset, mask in masks.items():
        for model in models:
            summary, long = summarize_model(model, subset=mask, **common)
            scores.append({"subset": subset, **summary})
            per_env.append(long.assign(subset=subset))
        by_name = {m.name: m for m in models}
        for reference in args.reference or []:
            for model in models:
                if model.name != reference:
                    paired.append({"subset": subset, **paired_difference(model, by_name[reference],
                                                                         subset=mask, **common)})

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    scores_df = pd.DataFrame(scores)
    scores_df.to_csv(out / "scores.csv", index=False)
    pd.concat(per_env, ignore_index=True).to_csv(out / "per_env.csv", index=False)
    if paired:
        pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    if args.interactions:
        interaction_rows = []
        for subset, mask in masks.items():
            selected = truth if mask is None else truth.loc[mask]
            design = interaction_design(selected)
            design.to_csv(out / f"interaction_design_{subset}.csv", index=False)
            for model_index, model in enumerate(models):
                frames = [frame if mask is None else frame.loc[mask] for frame in model.runs]
                rectangles = pd.concat([
                    interaction_contrasts(frame, design).assign(Seed=i, source=source)
                    for i, (frame, source) in enumerate(zip(frames, model.sources))
                ], ignore_index=True)
                rectangles.to_csv(out / f"interaction_rectangles_{model_index}_{subset}.csv.gz", index=False)
                for scope, values in [("all", rectangles), ("within_tester", rectangles[rectangles.same_tester])]:
                    result = summarize_interactions(values, n_boot=args.n_boot, seed=args.seed,
                                                    rank_only=model.rank_only)
                    interaction_rows.append({"model": model.name, "subset": subset, "scope": scope, **result})
        pd.DataFrame(interaction_rows).to_csv(out / "interaction_scores.csv", index=False)
    if args.diagnostics:
        train_meta = read_id_env(data / "X_train.csv")
        diagnostic_scores, diagnostic_envs = [], []
        for model in models:
            for source, frame in zip(model.sources, model.runs):
                summary, detail = diagnostic_metrics(frame, train_meta, rank_only=model.rank_only,
                                                     n_boot=args.n_boot)
                diagnostic_scores.append(summary.assign(model=model.name, source=source))
                diagnostic_envs.append(detail.assign(model=model.name, source=source))
        pd.concat(diagnostic_scores, ignore_index=True).to_csv(out / "diagnostic_scores.csv", index=False)
        pd.concat(diagnostic_envs, ignore_index=True).to_csv(out / "diagnostic_per_env.csv", index=False)
    write_json(out / "manifest.json", {
        "created_utc": utc_now(),
        "git": git_state(),
        "invocation": invocation(),
        "settings": {**common, "subsets": list(masks), "diagnostics": args.diagnostics,
                     "interactions": args.interactions,
                     "interaction_bootstrap": "shared environment/hybrid endpoint multiplicities and resampled training seeds; "
                                              "equal total weight per surviving environment pair; conditional approximate intervals",
                     "interaction_relative_zero_tolerance": 1e-6},
        "diagnostics_source": file_record(REPO_ROOT / "utils" / "diagnostics.py") if args.diagnostics or args.interactions else None,
        "truth": {
            "x_test": file_record(data / "X_test.csv"),
            "y_test": file_record(data / "y_test.csv"),
            "n_rows": int(len(truth)),
            "n_envs": int(truth["Env"].nunique()),
        },
        "models": {m.name: {"rank_only": m.rank_only, "files": [file_record(p) for p in m.sources]}
                   for m in models},
    })

    pd.set_option("display.width", 220)
    cols = ["subset", "model", "n_seeds", "n_envs_defined", "env_pcc", "env_pcc_lo", "env_pcc_hi",
            "env_pcc_seed_sd", "env_mse"]
    print("\n" + scores_df[cols].to_string(index=False, float_format="%.3f"))
    if paired:
        print("\n" + pd.DataFrame(paired).to_string(index=False, float_format="%.3f"))
    print(f"\n[INFO] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
