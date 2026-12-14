#!/usr/bin/env python3
"""PARaBra trained year-ahead and scored on each past year, as the 26-model panel is.

For each year Y that scripts/year_ahead_panel.py scores, PARaBra (utils/parabra.py) is
fitted on the raw plot yields of every year before Y, in the states of Y's environments,
and predicts Y's rows from its state averages. The rows, the new/all/known subsets and
the scorer are the panel's, so PARaBra's per-environment scores sit next to the panel's.

Before any year is scored, the port must reproduce the August 2024 submission (fit on
2014-2023, predictions for the 2024 template; no 2024 yields are read).

Pre-registered in docs/DEVELOPMENT_PLAN.md (2026-12-14, "PARaBra on the year-ahead
folds"). Reads the raw 2014-2023 trait file, the hybrid genotype file, X_train ids,
y_train and the 2024 template's Env and Hybrid columns.

    python scripts/parabra_year_ahead.py --output-dir data/results/parabra_year_ahead/v1
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.year_ahead_panel import score_fold  # noqa: E402
from utils.data_integrity import extract_hybrid_series  # noqa: E402
from utils.parabra import (  # noqa: E402
    author_gaussian_kernel,
    build_response,
    fit_full_rank_megasem,
    kernel_feature_gram,
    mean_impute_markers,
    predict_rows,
    read_genotypes,
)
from utils.provenance import file_record, git_state, invocation, utc_now, write_json  # noqa: E402

TRAITS = "Training_data/1_Training_Trait_Data_2014_2023.csv"
GENOTYPES = "Training_data/5_Genotype_Data_All_2014_2025_Hybrids_numerical.txt"
TEMPLATE_2024 = "Testing_data/1_Submission_Template_2024.csv"
# The port vs the August 2024 submission. The kernel and Gram matrix are float32, so predictions
# move by ~1e-3 with the BLAS thread count alone (0.00097 between 1 and 8 threads).
REPRODUCTION_MIN_ENV_R = 0.99999    # within-environment Pearson r, every 2024 environment
REPRODUCTION_MAX_ABS = 0.005        # max |prediction difference| (prediction SD ~1.9)
COMPARISON_MODELS = ("ridge_het_w1", "ridge_l1", "rbf_t1")
PRIMARY_YEARS = (2018, 2020, 2022)  # the forward folds fwd_2018 / fwd_2020 / fwd_2022


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def fit_year(traits, before_year, states, genotype_index, feature_gram):
    """Fit PARaBra on the years before before_year in the given states."""
    response, facts = build_response(traits, before_year, states, genotype_index)
    fit = fit_full_rank_megasem(
        response.to_numpy(dtype=np.float64),
        feature_gram,
        genotype_index.get_indexer(response.index).astype(np.int64),
        response.columns.astype(str).tolist(),
    )
    return fit, response.columns.astype(str).tolist(), facts


def load_rows(data_dir: Path) -> pd.DataFrame:
    """The panel's rows: Env, Hybrid, year and yield of every 2014-2023 training row."""
    path = data_dir / "X_train.csv"
    rows = pd.read_csv(path, usecols=["id", "Env"])
    rows["Hybrid"] = extract_hybrid_series(rows["id"], rows["Env"], source=str(path)).to_numpy()
    rows["y"] = pd.read_csv(data_dir / "y_train.csv")["Yield_Mg_ha"].to_numpy()
    rows["year"] = rows["Env"].str.rsplit("_", n=1).str[1].astype(int)
    return rows.drop(columns="id")


def macro(pcc: pd.Series) -> float:
    return float(pcc.fillna(0.0).mean())


def compare(per_env: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """PARaBra's macro env-PCC, its rank in the panel, and paired differences, per year and subset."""
    rng = np.random.default_rng(seed)
    out = []
    for (year, subset), part in per_env.groupby(["year", "subset"]):
        wide = part.pivot(index="Env", columns="model", values="pcc").fillna(0.0)
        if "parabra" not in wide:
            continue
        draws = rng.integers(0, len(wide), size=(n_boot, len(wide)))
        scores = wide.mean(axis=0)
        p = wide["parabra"].to_numpy()
        boot = p[draws].mean(axis=1)
        row = {"year": year, "subset": subset, "n_envs": len(wide), "parabra": scores["parabra"],
               "parabra_lo": np.percentile(boot, 2.5), "parabra_hi": np.percentile(boot, 97.5),
               "rank": int((scores > scores["parabra"]).sum() + 1), "n_models": len(scores),
               "best_panel_model": scores.drop("parabra").idxmax(), "best_panel": scores.drop("parabra").max()}
        for name in COMPARISON_MODELS:
            if name not in wide:
                continue
            d = p - wide[name].to_numpy()
            dboot = d[draws].mean(axis=1)
            row[name] = scores[name]
            row[f"diff_{name}"] = float(d.mean())
            row[f"diff_{name}_lo"] = float(np.percentile(dboot, 2.5))
            row[f"diff_{name}_hi"] = float(np.percentile(dboot, 97.5))
            row[f"envs_better_{name}"] = int((d > 0).sum())
        out.append(row)
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default="data", help="Holds Training_data/ and Testing_data/.")
    parser.add_argument("--data-dir", default="data/maize_data_2014-2023_vs_2024_v2")
    parser.add_argument("--panel-dir", default="data/results/year_ahead_panel/v1")
    parser.add_argument("--reference-submission",
                        default="data/results/parabra/parabra-python-zsemf-j5319272/parabra_submission.csv")
    parser.add_argument("--output-dir", default="data/results/parabra_year_ahead/v1")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    raw, out = Path(args.raw_dir), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()

    log("Read genotypes and build the Gaussian kernel over every genotyped hybrid.")
    genotype = read_genotypes(raw / GENOTYPES)
    markers, n_missing = mean_impute_markers(genotype.to_numpy(copy=False))
    kernel, mean_distance = author_gaussian_kernel(markers, phi=1.0)
    feature_gram = kernel_feature_gram(kernel)
    del markers, kernel
    traits = pd.read_csv(raw / TRAITS, usecols=["Env", "Year", "Hybrid", "Yield_Mg_ha"])
    log(f"{genotype.shape[0]:,} hybrids x {genotype.shape[1]:,} markers, {n_missing:,} imputed; "
        f"mean distance {mean_distance:.6f}; {len(traits):,} raw plot rows")

    # R0: the port must reproduce the August 2024 submission before any year is scored.
    template = pd.read_csv(raw / TEMPLATE_2024, usecols=["Env", "Hybrid"])
    fit, env_names, _ = fit_year(traits, 2024, set(template["Env"].str[:2]), genotype.index, feature_gram)
    pred, fallback = predict_rows(fit.predictions, env_names, genotype.index, template["Env"], template["Hybrid"])
    reference = pd.read_csv(args.reference_submission)
    merged = template.assign(Pred=pred).merge(reference, on=["Env", "Hybrid"], how="inner", validate="one_to_one")
    if len(merged) != len(template) or fallback.any():
        raise SystemExit("R0: the 2024 template and the August submission do not line up")
    gap = float(np.abs(merged["Pred"] - merged["Yield_Mg_ha"]).max())
    env_r = float(min(np.corrcoef(part["Pred"], part["Yield_Mg_ha"])[0, 1] for _, part in merged.groupby("Env")))
    passed = gap <= REPRODUCTION_MAX_ABS and env_r >= REPRODUCTION_MIN_ENV_R
    write_json(out / "reproduction_2024.json", {
        "rows": len(merged), "max_abs_difference": gap, "min_within_env_r": env_r,
        "max_abs_allowed": REPRODUCTION_MAX_ABS, "min_within_env_r_allowed": REPRODUCTION_MIN_ENV_R,
        "reference": file_record(args.reference_submission), "passed": passed})
    log(f"R0: vs the August 2024 submission, max |difference| {gap:.3g}, "
        f"lowest within-environment r {env_r:.9f} ({len(merged):,} rows)")
    if not passed:
        raise SystemExit("R0 failed: the port does not reproduce the August 2024 submission")

    rows = load_rows(Path(args.data_dir))
    years = pd.read_csv(Path(args.panel_dir) / "folds.csv")["year"].astype(int).tolist()
    per_env, predictions, folds, fit_facts = [], [], [], []
    for year in years:
        train, held = rows[rows["year"] < year], rows[rows["year"] == year].reset_index(drop=True)
        new = ~held["Hybrid"].isin(set(train["Hybrid"])).to_numpy()
        states = set(held["Env"].str[:2])
        fit, env_names, facts = fit_year(traits, year, states, genotype.index, feature_gram)
        pred, fallback = predict_rows(fit.predictions, env_names, genotype.index, held["Env"], held["Hybrid"])
        per_env.append(score_fold(year, held, {"parabra": pred}, new))
        predictions.append(held[["Env", "Hybrid"]].assign(year=year, Pred=pred, new=new, state_fallback=fallback)
                           .drop_duplicates(["Env", "Hybrid"]))
        for stage, records in (("first", fit.first_stage), ("second", fit.second_stage)):
            fit_facts.append(pd.DataFrame(records).assign(year=year, stage=stage))
        first_h2 = np.array([r["h2"] for r in fit.first_stage])
        folds.append({"year": year, **facts, "target_states": len(states),
                      "fallback_rows": int(fallback.sum()),
                      "fallback_envs": int(held.loc[fallback, "Env"].nunique()),
                      "fallback_states": ",".join(sorted(set(held.loc[fallback, "Env"].str[:2]))),
                      "first_stage_h2_median": float(np.median(first_h2)),
                      "unconverged": int(sum(not r["converged"] for r in fit.first_stage + fit.second_stage))})
        log(f"{year}: {facts['environments']} training environments, {facts['fit_hybrids']:,} hybrids, "
            f"{int(fallback.sum()):,} rows without a training state")
    per_env = pd.concat(per_env, ignore_index=True)

    panel = pd.read_csv(Path(args.panel_dir) / "per_env_pcc.csv.gz")
    comparison = compare(pd.concat([panel, per_env], ignore_index=True), args.n_boot, args.seed)

    per_env.to_csv(out / "per_env_pcc.csv.gz", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv.gz", index=False)
    pd.DataFrame(folds).to_csv(out / "folds.csv", index=False)
    pd.concat(fit_facts, ignore_index=True).to_csv(out / "fit_facts.csv", index=False)
    comparison.to_csv(out / "comparison.csv", index=False)
    write_json(out / "manifest.json", {
        "created_utc": utc_now(), "git": git_state(), "invocation": invocation(),
        "runtime_seconds": time.monotonic() - start,
        "inputs": {"traits": file_record(raw / TRAITS), "genotypes": file_record(raw / GENOTYPES),
                   "template_2024": file_record(raw / TEMPLATE_2024),
                   "X_train": file_record(Path(args.data_dir) / "X_train.csv", hash_contents=False),
                   "y_train": file_record(Path(args.data_dir) / "y_train.csv"),
                   "panel_per_env": file_record(Path(args.panel_dir) / "per_env_pcc.csv.gz")},
        "settings": {"phi": 1.0, "min_observations": 100, "n_boot": args.n_boot, "seed": args.seed,
                     "genotyped_hybrids": int(genotype.shape[0]), "markers": int(genotype.shape[1]),
                     "mean_distance": mean_distance},
    })

    pd.set_option("display.width", 220)
    cols = ["year", "subset", "parabra", "parabra_lo", "parabra_hi", "rank", "best_panel_model", "best_panel",
            *[c for m in COMPARISON_MODELS for c in (m, f"diff_{m}", f"diff_{m}_lo", f"diff_{m}_hi")]]
    print("\n" + comparison[comparison["subset"] != "known"][cols].to_string(index=False, float_format="%.3f"))
    for subset in ("new", "all"):
        part = comparison[(comparison["subset"] == subset) & comparison["year"].isin(PRIMARY_YEARS)]
        print(f"forward folds, {subset}: PARaBra mean {part['parabra'].mean():.3f}; "
              + ", ".join(f"{m} {part[m].mean():.3f}" for m in COMPARISON_MODELS))
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
