#!/usr/bin/env python3
"""Does reweighting past environments toward a new year make past-year validation track it?

Importance-weighted validation (Sugiyama, Krauledat & Mueller, JMLR 2007), with the
density ratio estimated by a classifier that separates the new year's environments from
the earlier ones (Bickel et al., ICML 2007; "adversarial validation", Pan et al. 2020).
Run on the G2F history only, with the per-environment scores of
scripts/year_ahead_panel.py.

For each pseudo-test year Y, every environment of the earlier new-panel years gets the
weight w = P(Y | x) / P(earlier | x) * n_earlier / n_Y, from label-free features x:

  env inputs    the first 5 principal components of its weather and soil inputs
  new hybrids   those unseen in the years before its own: number, mean and SD of
                heterozygosity, share whose tester / line was seen before, number of
                testers, and genomic closeness to the hybrids seen before (median over
                new hybrids of the mean of their top 5 marker correlations)

Probabilities are out-of-fold (5-fold), so no environment is weighted by a classifier
that saw it. Weighted validation is sum_e w_e^lam r_e / sum_e w_e^lam, where r_e is the
model's PCC on environment e's new hybrids (undefined counts as 0) and lam flattens the
weights (Shimodaira 2000; Sugiyama et al. 2007): 0 is a plain mean over environments,
1 full importance weighting.

The rule (RULE) is pre-registered in docs/DEVELOPMENT_PLAN.md (2026-12-14, "Reweighting
past environments toward the new year"). The weights use no yields; yields enter only
through the per-environment scores. Never reads X_test or y_test.

    python scripts/reweighted_validation.py --output-dir data/results/reweighted_validation/v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.year_ahead_panel import ENV_PAIRS, RULE as PANEL_RULE, contrast_signs, load_history  # noqa: E402
from utils.provenance import file_record, git_state, invocation, utc_now, write_json  # noqa: E402

RULE = {
    "lam": 0.5,             # weight flattening for the ruled statistic
    "ceiling_min": 0.7,     # step 1's same-year ceiling: below it a year cannot rank models
    "rho_min": 0.7,         # rank tracking, every informative pseudo-test year
    "ess_min": 5.0,         # effective number of weighted environments, every informative year
    "env_agree_min": 0.75,  # share of (env pair, informative year) sign agreements
}
LAMBDAS = (0.0, 0.25, 0.5, 1.0)
N_ENV_PCS = 5
TOP_R = 5
CLASSIFIER_C = 1.0
N_FOLDS = 5
FEATURES = ["log_new", "het_mean", "het_sd", "tester_seen", "line_seen", "log_testers", "closeness",
            *[f"env_pc{i + 1}" for i in range(N_ENV_PCS)]]


def new_hybrid_features(rows: pd.DataFrame, names: pd.Index, M: np.ndarray) -> pd.DataFrame:
    """Per environment: the makeup of its new hybrids, relative to the years before its own."""
    first = rows.groupby("Hybrid")["year"].min()
    Z = M - M.mean(axis=1, keepdims=True)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)  # rows of Z @ Z.T are marker correlations
    out = []
    for year in sorted(rows["year"].unique()):
        before = rows[rows["year"] < year]
        new = rows[(rows["year"] == year) & (rows["Hybrid"].map(first) == year)]
        if before.empty or new.empty:
            continue
        seen = pd.Index(before["Hybrid"].unique())
        new_hybrids = pd.Index(new["Hybrid"].unique())
        R = Z[names.get_indexer(new_hybrids)] @ Z[names.get_indexer(seen)].T
        closeness = pd.Series(np.sort(R, axis=1)[:, -TOP_R:].mean(axis=1), index=new_hybrids)
        testers, lines = set(before["tester"]), set(before["line"])
        for env, part in new.drop_duplicates(["Env", "Hybrid"]).groupby("Env"):
            out.append({
                "Env": env, "year": year,
                "log_new": float(np.log(len(part))),
                "het_mean": float(part["het"].mean()),
                "het_sd": float(part["het"].std()) if len(part) > 1 else 0.0,
                "tester_seen": float(part["tester"].isin(testers).mean()),
                "line_seen": float(part["line"].isin(lines).mean()),
                "log_testers": float(np.log(part["tester"].nunique())),
                "closeness": float(closeness[part["Hybrid"]].median()),
            })
    return pd.DataFrame(out).set_index("Env")


def env_input_pcs(env_x: pd.DataFrame, envs: pd.Index, k: int = N_ENV_PCS) -> pd.DataFrame:
    """Principal components of the weather and soil inputs over the given environments."""
    x = env_x.loc[envs]
    keep = (x.isna().mean() <= 0.1) & (x.std() > 0)
    z = ((x.loc[:, keep] - x.loc[:, keep].mean()) / x.loc[:, keep].std()).fillna(0.0).to_numpy()
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    return pd.DataFrame(z @ vt[:k].T, index=envs, columns=[f"env_pc{i + 1}" for i in range(k)])


def density_ratio_weights(x_pool: np.ndarray, x_target: np.ndarray, seed: int = 0) -> tuple[np.ndarray, float]:
    """Out-of-fold classifier odds that a pool environment belongs to the target year, and the AUC."""
    x = np.vstack([x_pool, x_target])
    y = np.r_[np.zeros(len(x_pool)), np.ones(len(x_target))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=CLASSIFIER_C, max_iter=5000))
    cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    p = np.clip(cross_val_predict(clf, x, y, cv=cv, method="predict_proba")[:, 1], 1e-6, 1 - 1e-6)
    w = p[: len(x_pool)] / (1 - p[: len(x_pool)]) * len(x_pool) / len(x_target)
    return w, float(roc_auc_score(y, p))


def ess(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / (w ** 2).sum())


def wide_scores(per_env: pd.DataFrame, years: list[int], models: list[str]) -> pd.DataFrame:
    """(models x envs) PCC on new hybrids for the given years; undefined counts as 0."""
    part = per_env[(per_env["subset"] == "new") & per_env["year"].isin(years)]
    return part.pivot(index="model", columns="Env", values="pcc").reindex(models).fillna(0.0)


def rho(a, b) -> float:
    return float(spearmanr(a, b).statistic)


def analyze(per_env: pd.DataFrame, features: pd.DataFrame, env_x: pd.DataFrame, panel_years: list[int],
            targets: list[int], n_boot: int = 2000, seed: int = 0) -> dict:
    models = sorted(per_env["model"].unique())
    rng = np.random.default_rng(seed)
    out = {}
    for y in targets:
        pool_years = [v for v in panel_years if v < y]
        pool, target = wide_scores(per_env, pool_years, models), wide_scores(per_env, [y], models)
        envs = pool.columns.append(target.columns)
        missing = set(envs) - set(features.index)
        if missing:
            raise ValueError(f"{y}: no features for {sorted(missing)[:5]}")
        x = features.loc[envs].join(env_input_pcs(env_x, envs))[FEATURES].to_numpy()
        w, auc = density_ratio_weights(x[: pool.shape[1]], x[pool.shape[1]:], seed)
        score = target.mean(axis=1).to_numpy()
        plain = np.mean([wide_scores(per_env, [v], models).mean(axis=1).to_numpy() for v in pool_years], axis=0)
        val = {lam: pool.to_numpy() @ w ** lam / (w ** lam).sum() for lam in LAMBDAS}
        primary = val[RULE["lam"]]
        boot = [rho(primary, target.to_numpy()[:, rng.integers(0, target.shape[1], target.shape[1])].mean(axis=1))
                for _ in range(n_boot)]
        sv, st = contrast_signs(primary, models), contrast_signs(score, models)
        lam_w = w ** RULE["lam"] / (w ** RULE["lam"]).sum()
        year_of = features.loc[pool.columns, "year"].to_numpy()
        chosen = int(np.argmax(primary))
        out[y] = {
            "pool_years": pool_years, "n_pool_envs": int(pool.shape[1]), "n_target_envs": int(target.shape[1]),
            "classifier_auc": auc,
            "ess": {str(lam): ess(w ** lam) for lam in LAMBDAS},
            "rho": rho(primary, score),
            "rho_boot_lo": float(np.percentile(boot, 2.5)), "rho_boot_hi": float(np.percentile(boot, 97.5)),
            "rho_by_lam": {str(lam): rho(v, score) for lam, v in val.items()},
            "rho_plain_year_mean": rho(plain, score),
            "env_agree": int(((sv == st) & (sv != 0)).sum()),
            "chosen_by_validation": models[chosen],
            "chosen_target_rank": int((score > score[chosen]).sum() + 1),
            "regret": float(score.max() - score[chosen]),
            "weight_share_by_year": {str(v): float(lam_w[year_of == v].sum()) for v in pool_years},
            "top_envs": [(str(e), float(s)) for e, s in
                         sorted(zip(pool.columns, lam_w), key=lambda item: -item[1])[:8]],
            "weights": pd.DataFrame({"Env": pool.columns, "year": year_of, "w": w, "w_lam": lam_w}),
        }
    return out


def verdict(result: dict, ceilings: dict[int, float]) -> tuple[str, list[int]]:
    informative = [y for y in result if ceilings[y] >= RULE["ceiling_min"]]
    if not informative:
        return "UNINFORMATIVE", informative
    tracks = all(result[y]["rho"] >= RULE["rho_min"] and result[y]["ess"][str(RULE["lam"])] >= RULE["ess_min"]
                 for y in informative)
    env = sum(result[y]["env_agree"] for y in informative) >= RULE["env_agree_min"] * len(ENV_PAIRS) * len(informative)
    return ("PASS" if tracks and env else "FAIL"), informative


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/maize_data_2014-2023_vs_2024_v2")
    parser.add_argument("--panel-dir", default="data/results/year_ahead_panel/v1",
                        help="scripts/year_ahead_panel.py output: per_env_pcc.csv.gz and summary.json.")
    parser.add_argument("--output-dir", default="data/results/reweighted_validation/v1")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    panel_dir, out = Path(args.panel_dir), Path(args.output_dir)
    per_env = pd.read_csv(panel_dir / "per_env_pcc.csv.gz")
    step1 = json.loads((panel_dir / "summary.json").read_text())
    if step1["rule"] != PANEL_RULE:
        raise ValueError("panel summary was made under a different rule")
    panel_years = [int(y) for y in step1["years"]["new_panel"]]
    step1_targets = step1["results"]["new"]["targets"]
    targets = sorted(int(y) for y in step1_targets)
    ceilings = {int(y): float(t["ceiling_rho"]) for y, t in step1_targets.items()}

    rows, names, M, env_x = load_history(Path(args.data_dir))  # yields loaded but unused here
    features = new_hybrid_features(rows, names, M)
    result = analyze(per_env, features, env_x, panel_years, targets, seed=args.seed)
    call, informative = verdict(result, ceilings)

    out.mkdir(parents=True, exist_ok=True)
    features.to_csv(out / "env_features.csv")
    pd.concat([r.pop("weights").assign(target=y) for y, r in result.items()]).to_csv(out / "weights.csv", index=False)
    write_json(out / "summary.json", {
        "verdict": call, "informative_years": informative, "rule": RULE, "step1_ceilings": ceilings,
        "step1_rho": {int(y): t["rho"] for y, t in step1_targets.items()}, "features": FEATURES,
        "results": result,
    })
    write_json(out / "manifest.json", {
        "created_utc": utc_now(), "git": git_state(), "invocation": invocation(),
        "inputs": {"X_train": file_record(Path(args.data_dir) / "X_train.csv", hash_contents=False),
                   "per_env_pcc": file_record(panel_dir / "per_env_pcc.csv.gz"),
                   "panel_summary": file_record(panel_dir / "summary.json")},
        "settings": {"seed": args.seed, "lambdas": LAMBDAS, "classifier_C": CLASSIFIER_C, "n_folds": N_FOLDS},
    })

    for y, r in result.items():
        lam = str(RULE["lam"])
        print(f"\n{y} (pool {r['pool_years']}, {r['n_pool_envs']} envs): classifier AUC {r['classifier_auc']:.2f}, "
              f"ESS {r['ess'][lam]:.1f}")
        print(f"  rho weighted {r['rho']:.3f} [{r['rho_boot_lo']:.3f}, {r['rho_boot_hi']:.3f}] "
              f"(plain year mean {step1_targets[str(y)]['rho']:.3f}, step-1 ceiling {ceilings[y]:.3f})")
        print(f"  rho by lam {{{', '.join(f'{k}: {v:.3f}' for k, v in r['rho_by_lam'].items())}}}")
        print(f"  env agree {r['env_agree']}/{len(ENV_PAIRS)}; pick {r['chosen_by_validation']} "
              f"(rank {r['chosen_target_rank']}, regret {r['regret']:.3f})")
        print(f"  weight by year {{{', '.join(f'{k}: {v:.2f}' for k, v in r['weight_share_by_year'].items())}}}")
    print(f"\ninformative years {informative}; VERDICT {call}")
    print(f"[INFO] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
