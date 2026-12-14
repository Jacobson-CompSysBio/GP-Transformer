#!/usr/bin/env python3
"""Can a model's accuracy on past years predict its accuracy on a new year?

The accuracy-on-the-line test (Miller et al., ICML 2021), run on the G2F history
(2014-2023) only. A fixed panel of cheap, diverse models (see predict_panel) is
trained year-ahead -- on every year before Y -- and scored on year Y by macro
env-PCC on Y's new hybrids, as 2024 is, for every past year with new hybrids.

A new-panel year has at least half its rows from hybrids first seen that year
(2024: 88%). For each pseudo-test year -- a new-panel year with at least two
earlier new-panel years -- the validation a 2024 analyst would have, each model's
mean score over the earlier new-panel years, is compared with the year's own
score:

  rank tracking   Spearman rho over the panel, validation vs the pseudo-test year
  env contrasts   for each model pair that differs only in using environment
                  inputs (ENV_PAIRS), does the validation's sign of the difference
                  match the pseudo-test year's?
  ceilings        the same statistics between random halves of the pseudo-test
                  year's environments: what a same-year validation would achieve

The rule and its thresholds (RULE) are pre-registered in docs/DEVELOPMENT_PLAN.md
(2026-12-14, "Can past years track a new year?"). Reads X_train and y_train only;
never reads X_test or y_test.

    python scripts/year_ahead_panel.py --output-dir data/results/year_ahead_panel/v1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_test_structure import zscore_within_env  # noqa: E402
from scripts.cohort_ridge_baseline import N_ENV  # noqa: E402
from utils.data_integrity import extract_hybrid_series, split_hybrid_parents  # noqa: E402
from utils.provenance import file_record, git_state, invocation, utc_now, write_json  # noqa: E402
from utils.scoring import per_env_table  # noqa: E402

RULE = {
    "new_panel_share": 0.5,       # share of a year's rows from hybrids first seen that year
    "min_validation_years": 2,    # earlier new-panel years a pseudo-test year needs
    "rho_min": 0.7,               # rank tracking, every pseudo-test year
    "ceiling_min": 0.7,           # below this a pseudo-test year cannot tell models apart
    "env_agree_min": 0.75,        # share of (env pair, pseudo-test year) sign agreements
}
RIDGE_LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0)  # x mean kernel diagonal, as cohort_ridge_baseline
AD_LAMBDAS = (0.1, 1.0)
HET_WEIGHTS = (0.5, 1.0, 2.0)
KNN_K = (10, 100)
RBF_THETAS = (1.0, 0.25)          # bandwidth x median squared training distance
GCA_SHRINK = 5.0                  # pseudo-count shrinking tester and line means to 0
N_GENOTYPE_PCS = 20
N_ENV_PCS = 10
N_ENV_PCS_INTERACTION = 5
RN_PENALTIES = (1.0, 10.0)        # reaction-norm ridge alpha / training rows
ENV_THETAS = (1.0, 0.25)          # env-similarity bandwidth x median squared env distance
SITE_WEIGHT = 5.0                 # weight of same-site training environments
HGB_LEAVES = (15, 63)
# Each env-input model and its twin without environment inputs
ENV_PAIRS = {
    "rn_ridge_c1": "ridge_l1",
    "rn_ridge_c10": "ridge_l1",
    "envw_ridge_t1": "ridge_l1",
    "envw_ridge_t0.25": "ridge_l1",
    "site_ridge": "ridge_l1",
    "hgb_env_l15": "hgb_l15",
    "hgb_env_l63": "hgb_l63",
}
REFERENCE_NAMES = {"het_only": "het_only", "tester_mean": "tester_mean", "ridge": "ridge_l1",
                   "ridge_het": "ridge_het_w1"}


def load_history(data_dir: Path):
    """Training rows (Env, Hybrid, year, site, line, tester, het, y), markers per hybrid, env inputs."""
    path = data_dir / "X_train.csv"
    header = pd.read_csv(path, nrows=0).columns.tolist()
    marker_cols, env_cols = header[2:-N_ENV], header[-N_ENV:]
    rows, genotypes, envs = [], {}, []
    for chunk in pd.read_csv(path, chunksize=5000):
        markers = chunk[marker_cols].to_numpy(dtype=np.float32)
        if markers.max() > 1.0 or markers.min() < 0.0:
            raise ValueError(f"{path}: expected marker values in [0, 1]")
        hybrid = extract_hybrid_series(chunk["id"], chunk["Env"], source=str(path))
        rows.append(pd.DataFrame({"Env": chunk["Env"].to_numpy(), "Hybrid": hybrid.to_numpy(),
                                  "het": (4 * markers * (1 - markers)).mean(axis=1)}))
        for name, row in zip(hybrid.to_numpy(), markers):
            genotypes.setdefault(name, row)
        envs.append(chunk[["Env", *env_cols]].drop_duplicates("Env"))
    rows = pd.concat(rows, ignore_index=True)
    rows["y"] = pd.read_csv(data_dir / "y_train.csv")["Yield_Mg_ha"].to_numpy()
    if not np.isfinite(rows["y"].to_numpy(dtype=float)).all():
        raise ValueError("y_train contains missing yields")
    rows["year"] = rows["Env"].str.rsplit("_", n=1).str[1].astype(int)
    rows["site"] = rows["Env"].str.rsplit("_", n=1).str[0]
    line, tester = split_hybrid_parents(rows["Hybrid"])
    rows["line"], rows["tester"] = line.astype(str).to_numpy(), tester.astype(str).to_numpy()
    names = pd.Index(sorted(genotypes))
    M = np.stack([genotypes[h] for h in names]).astype(np.float64)
    env_x = pd.concat(envs).drop_duplicates("Env").set_index("Env").apply(pd.to_numeric, errors="coerce")
    return rows, names, M, env_x.dropna(axis=1, how="all")


def env_pcs(env_x: pd.DataFrame, train_envs: pd.Index, held_envs: pd.Index, k: int):
    """Env-input principal components fitted on the training environments."""
    xtr, xho = env_x.loc[train_envs], env_x.loc[held_envs]
    mu, sd = xtr.mean(), xtr.std()
    keep = (xtr.isna().mean() <= 0.1) & (sd > 0)
    ztr = ((xtr.loc[:, keep] - mu[keep]) / sd[keep]).fillna(0.0).to_numpy()
    zho = ((xho.loc[:, keep] - mu[keep]) / sd[keep]).fillna(0.0).to_numpy()
    _, _, vt = np.linalg.svd(ztr, full_matrices=False)
    return ztr @ vt[:k].T, zho @ vt[:k].T


def sq_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T, 0.0)


def median_offdiag(d2: np.ndarray) -> float:
    return float(np.median(d2[np.triu_indices(len(d2), 1)]))


def predict_panel(train: pd.DataFrame, held: pd.DataFrame, names: pd.Index, M: np.ndarray, D: np.ndarray,
                  env_x: pd.DataFrame) -> dict[str, np.ndarray]:
    """Every panel model's prediction for the held-out rows (within-env ranking is what is scored).

    Genotype only: het_only, tester_mean (reference_baselines.py recipes), gca (shrunken
    tester + line means), ridge_l* (additive marker ridge, train-centered markers),
    adridge_l* (additive + dominance kernels), ridge_het_w* (within-env z(ridge) + w z(het)),
    knn_* (mean of the k nearest training hybrids), rbf_t* (Gaussian-kernel ridge),
    hgb_l* (gradient boosting on 20 genotype PCs + het).
    Environment inputs: rn_ridge_c* (ridge + a genotype-PC x env-PC reaction-norm ridge on
    its residuals), envw_ridge_t* (ridge on hybrid means weighted by env-input similarity
    to each held-out env), site_ridge (same-site environments weighted SITE_WEIGHT x),
    hgb_env_l* (hgb_l* plus 10 env-input PCs).
    """
    yc = train["y"] - train.groupby("Env")["y"].transform("mean")
    t = yc.groupby(train["Hybrid"]).mean()
    tm, tc = float(t.mean()), t.to_numpy() - t.mean()
    tr = names.get_indexer(t.index)
    ho_hybrids = pd.Index(held["Hybrid"].unique())
    ho, ho_pos = names.get_indexer(ho_hybrids), ho_hybrids.get_indexer(held["Hybrid"])
    hi = t.index.get_indexer(train["Hybrid"])
    if (tr < 0).any() or (ho < 0).any():
        raise ValueError("hybrid without markers")

    A = M - M[tr].mean(axis=0)
    K, Kho = A[tr] @ A[tr].T, A[ho] @ A[tr].T
    s, U = np.linalg.eigh(K)

    def ridge(lam: float, rhs: np.ndarray, s=s, U=U, Kh=Kho) -> np.ndarray:
        shrink = 1.0 / (s + lam * s.sum() / len(s))
        coef = U.T @ rhs
        coef = coef * (shrink if rhs.ndim == 1 else shrink[:, None])
        return Kh @ (U @ coef)

    preds: dict[str, np.ndarray] = {}
    slope, intercept = np.polyfit(train["het"].to_numpy(dtype=float), yc.to_numpy(dtype=float), 1)
    preds["het_only"] = intercept + slope * held["het"].to_numpy(dtype=float)
    preds["tester_mean"] = held["tester"].map(yc.groupby(train["tester"]).mean()).fillna(0.0).to_numpy(dtype=float)

    hyb = pd.DataFrame({"t": t.to_numpy()}, index=t.index)
    hyb["line"], hyb["tester"] = split_hybrid_parents(pd.Series(t.index, index=t.index))
    by_tester = hyb.groupby("tester")["t"]
    tau = by_tester.sum() / (by_tester.count() + GCA_SHRINK)
    by_line = (hyb["t"] - hyb["tester"].map(tau)).groupby(hyb["line"])
    ell = by_line.sum() / (by_line.count() + GCA_SHRINK)
    preds["gca"] = (held["tester"].map(tau).fillna(0.0) + held["line"].map(ell).fillna(0.0)).to_numpy(dtype=float)

    for lam in RIDGE_LAMBDAS:
        preds[f"ridge_l{lam:g}"] = (ridge(lam, tc) + tm)[ho_pos]

    scored = held[["Env"]].assign(ridge=preds["ridge_l1"], het=held["het"].to_numpy(dtype=float))
    z_ridge, z_het = zscore_within_env(scored, "ridge"), zscore_within_env(scored, "het")
    for w in HET_WEIGHTS:
        preds[f"ridge_het_w{w:g}"] = (z_ridge + w * z_het).fillna(0.0).to_numpy(dtype=float)

    Dc = D - D[tr].mean(axis=0)
    KD, KDho = Dc[tr] @ Dc[tr].T, Dc[ho] @ Dc[tr].T
    ka, kd = np.trace(K) / len(K), np.trace(KD) / len(KD)
    s_ad, U_ad = np.linalg.eigh(K / ka + KD / kd)
    for lam in AD_LAMBDAS:
        preds[f"adridge_l{lam:g}"] = (ridge(lam, tc, s_ad, U_ad, Kho / ka + KDho / kd) + tm)[ho_pos]

    d2_ho = sq_dist(A[ho], A[tr])
    nearest = np.argsort(d2_ho, axis=1)
    for k in KNN_K:
        preds[f"knn_{k}"] = t.to_numpy()[nearest[:, :k]].mean(axis=1)[ho_pos]

    d2_tr = sq_dist(A[tr], A[tr])
    med = median_offdiag(d2_tr)
    for theta in RBF_THETAS:
        alpha = solve(np.exp(-d2_tr / (theta * med)) + np.eye(len(tr)), tc, assume_a="pos")
        preds[f"rbf_t{theta:g}"] = (np.exp(-d2_ho / (theta * med)) @ alpha + tm)[ho_pos]

    top = np.argsort(s)[::-1][:N_GENOTYPE_PCS]
    gpc_tr, gpc_ho = U[:, top] * np.sqrt(s[top]), Kho @ U[:, top] / np.sqrt(s[top])
    train_envs, held_envs = pd.Index(sorted(train["Env"].unique())), pd.Index(sorted(held["Env"].unique()))
    ei, ei_ho = train_envs.get_indexer(train["Env"]), held_envs.get_indexer(held["Env"])
    epc_tr, epc_ho = env_pcs(env_x, train_envs, held_envs, N_ENV_PCS)

    # reaction norm: (genotype PCs, het) x env PCs on the ridge's training residuals
    fitted = ridge(1.0, tc, Kh=K) + tm
    resid = yc.to_numpy(dtype=float) - fitted[hi]
    g_mu, g_sd = gpc_tr.mean(0), gpc_tr.std(0)
    e_mu, e_sd = epc_tr[:, :N_ENV_PCS_INTERACTION].mean(0), epc_tr[:, :N_ENV_PCS_INTERACTION].std(0)
    h_mu, h_sd = train["het"].mean(), train["het"].std()

    def interactions(gpc, het, epc):
        g = np.column_stack([(gpc - g_mu) / g_sd, (het - h_mu) / h_sd])
        e = (epc[:, :N_ENV_PCS_INTERACTION] - e_mu) / e_sd
        return (g[:, :, None] * e[:, None, :]).reshape(len(g), -1)

    x_rn = interactions(gpc_tr[hi], train["het"].to_numpy(dtype=float), epc_tr[ei])
    x_rn_ho = interactions(gpc_ho[ho_pos], held["het"].to_numpy(dtype=float), epc_ho[ei_ho])
    for c in RN_PENALTIES:
        model = Ridge(alpha=c * len(x_rn)).fit(x_rn, resid)
        preds[f"rn_ridge_c{c:g}"] = preds["ridge_l1"] + model.predict(x_rn_ho)

    # ridge on hybrid means weighted toward each held-out environment
    sums, counts = np.zeros((len(t), len(train_envs))), np.zeros((len(t), len(train_envs)))
    np.add.at(sums, (hi, ei), yc.to_numpy(dtype=float))
    np.add.at(counts, (hi, ei), 1.0)

    def weighted_ridge(W: np.ndarray) -> np.ndarray:
        num, den = sums @ W.T, counts @ W.T
        ok = den > 1e-12
        T = np.where(ok, num / np.where(ok, den, 1.0), t.to_numpy()[:, None])
        P = ridge(1.0, T - T.mean(axis=0)) + T.mean(axis=0)
        return P[ho_pos, ei_ho]

    d2_env = sq_dist(epc_ho, epc_tr)
    med_env = median_offdiag(sq_dist(epc_tr, epc_tr))
    for theta in ENV_THETAS:
        preds[f"envw_ridge_t{theta:g}"] = weighted_ridge(np.exp(-d2_env / (theta * med_env)))
    site_tr = train_envs.str.rsplit("_", n=1).str[0].to_numpy()
    site_ho = held_envs.str.rsplit("_", n=1).str[0].to_numpy()
    preds["site_ridge"] = weighted_ridge(1.0 + (SITE_WEIGHT - 1.0) * (site_ho[:, None] == site_tr[None, :]))

    x_g = np.column_stack([gpc_tr[hi], train["het"].to_numpy(dtype=float)])
    x_g_ho = np.column_stack([gpc_ho[ho_pos], held["het"].to_numpy(dtype=float)])
    for leaves in HGB_LEAVES:
        for name, x, x_ho in ((f"hgb_l{leaves}", x_g, x_g_ho),
                              (f"hgb_env_l{leaves}", np.column_stack([x_g, epc_tr[ei]]),
                               np.column_stack([x_g_ho, epc_ho[ei_ho]]))):
            model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=leaves,
                                                  min_samples_leaf=100, l2_regularization=1.0,
                                                  early_stopping=False, random_state=0)
            preds[name] = model.fit(x, yc.to_numpy(dtype=float)).predict(x_ho)

    for name, pred in preds.items():
        if pred.shape != (len(held),) or not np.isfinite(pred).all():
            raise ValueError(f"{name}: bad predictions")
    return preds


def score_fold(year: int, held: pd.DataFrame, preds: dict[str, np.ndarray], new: np.ndarray) -> pd.DataFrame:
    """Per-environment PCC of every model on the new, all and known held-out hybrids."""
    tables = []
    for subset, mask in (("new", new), ("all", np.ones(len(held), bool)), ("known", ~new)):
        if not mask.any():
            continue
        base = held.loc[mask, ["Env", "Hybrid", "y"]].rename(columns={"y": "Actual"})
        for model, pred in preds.items():
            table = per_env_table(base.assign(Pred=pred[mask]), rank_only=True)
            tables.append(table[["Env", "n", "pcc"]].assign(year=year, subset=subset, model=model))
    return pd.concat(tables, ignore_index=True)


def env_matrix(per_env: pd.DataFrame, year: int, subset: str, models: list[str]) -> np.ndarray:
    """(models x envs) per-env PCC, undefined counted as 0 (the paper's macro env-PCC policy)."""
    part = per_env[(per_env["year"] == year) & (per_env["subset"] == subset)]
    wide = part.pivot(index="model", columns="Env", values="pcc").reindex(models)
    return wide.fillna(0.0).to_numpy()


def rho(a: np.ndarray, b: np.ndarray) -> float:
    return float(spearmanr(a, b).statistic)


def contrast_signs(scores: pd.Series | np.ndarray, models: list[str]) -> np.ndarray:
    s = pd.Series(np.asarray(scores), index=models)
    return np.sign(np.array([s[on] - s[off] for on, off in ENV_PAIRS.items()]))


def analyze(per_env: pd.DataFrame, years: dict, subset: str = "new", n_splits: int = 200,
            n_boot: int = 2000, seed: int = 0) -> dict:
    """Rank tracking, env contrasts and their same-year ceilings for every pseudo-test year."""
    models = sorted(per_env["model"].unique())
    scored_years = sorted(per_env.loc[per_env["subset"] == subset, "year"].unique())
    macro = pd.DataFrame({y: env_matrix(per_env, y, subset, models).mean(axis=1) for y in scored_years},
                         index=models)
    panel_years = [y for y in years["new_panel"] if y in scored_years]
    targets = [y for y in panel_years if sum(v < y for v in panel_years) >= RULE["min_validation_years"]]

    out = {"subset": subset, "models": models, "targets": {}, "scores": macro}
    rng = np.random.default_rng(seed)
    split_agree = np.zeros((n_splits, len(targets)), dtype=int)
    for j, y in enumerate(targets):
        validators = [v for v in panel_years if v < y]
        val = macro[validators].mean(axis=1).to_numpy()
        target = macro[y].to_numpy()
        P = env_matrix(per_env, y, subset, models)
        half = P.shape[1] // 2
        split_rho = []
        for b in range(n_splits):
            perm = rng.permutation(P.shape[1])
            a, c = P[:, perm[:half]].mean(axis=1), P[:, perm[half:]].mean(axis=1)
            split_rho.append(rho(a, c))
            sa, sc = contrast_signs(a, models), contrast_signs(c, models)
            split_agree[b, j] = int(((sa == sc) & (sa != 0)).sum())
        boot = [rho(val, P[:, rng.integers(0, P.shape[1], P.shape[1])].mean(axis=1)) for _ in range(n_boot)]
        sv, st = contrast_signs(val, models), contrast_signs(target, models)
        line = pearsonr(val, target)
        slope, intercept = np.polyfit(val, target, 1)
        chosen = int(np.argmax(val))
        prev = max(validators)
        out["targets"][y] = {
            "validation_years": validators,
            "n_envs": int(P.shape[1]),
            "rho": rho(val, target),
            "rho_boot_lo": float(np.percentile(boot, 2.5)),
            "rho_boot_hi": float(np.percentile(boot, 97.5)),
            "ceiling_rho": float(np.median(split_rho)),
            "pearson_r": float(line.statistic),
            "line_slope": float(slope),
            "line_intercept": float(intercept),
            "chosen_by_validation": models[chosen],
            "chosen_target_rank": int((target > target[chosen]).sum() + 1),
            "regret": float(target.max() - target[chosen]),
            "rho_previous_panel_year": rho(macro[prev].to_numpy(), target),
            "env_contrasts": {on: {"validation": float(val[models.index(on)] - val[models.index(off)]),
                                   "target": float(target[models.index(on)] - target[models.index(off)])}
                              for on, off in ENV_PAIRS.items()},
            "env_agree": int(((sv == st) & (sv != 0)).sum()),
        }
        extra = [v for v in years["extra"] if v < y and v in scored_years]
        if extra:
            with_extra = macro[sorted(validators + extra)].mean(axis=1).to_numpy()
            out["targets"][y]["rho_with_partial_panel_years"] = rho(with_extra, target)
    n_cases = len(ENV_PAIRS) * len(targets)
    out["env_agree"] = sum(t["env_agree"] for t in out["targets"].values())
    out["env_cases"] = n_cases
    out["env_ceiling_agree"] = float(np.median(split_agree.sum(axis=1)))
    out["year_agreement"] = macro[scored_years].corr(method="spearman")
    return out


def verdict(result: dict) -> str:
    targets = result["targets"].values()
    if any(t["ceiling_rho"] < RULE["ceiling_min"] for t in targets):
        return "UNINFORMATIVE"
    coarse = all(t["rho"] >= RULE["rho_min"] for t in targets)
    env = result["env_agree"] >= RULE["env_agree_min"] * result["env_cases"]
    if coarse and env:
        return "PASS"
    return "PARTIAL" if coarse else "FAIL"


def check_reference(per_env: pd.DataFrame, path: Path) -> float:
    """Largest gap to the recorded reference_baselines.py scores on the v1 forward folds."""
    recorded = pd.read_csv(path)
    gaps = []
    for _, row in recorded[recorded["fold_id"].astype(str).str.startswith("fwd_")].iterrows():
        if row["model"] not in REFERENCE_NAMES:
            continue
        year = int(str(row["fold_id"]).split("_")[1])
        part = per_env[(per_env["year"] == year) & (per_env["subset"] == row["subset"])
                       & (per_env["model"] == REFERENCE_NAMES[row["model"]])]
        if not part.empty:
            gaps.append(abs(part["pcc"].fillna(0.0).mean() - row["env_pcc"]))
    if not gaps:
        raise ValueError(f"{path}: no comparable reference scores")
    return float(max(gaps))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/maize_data_2014-2023_vs_2024_v2")
    parser.add_argument("--output-dir", default="data/results/year_ahead_panel/v1")
    parser.add_argument("--reference-scores", default="data/results/reference_baselines/forward_panel_v1/scores.csv",
                        help="Recorded reference_baselines.py scores the panel's copies must reproduce.")
    parser.add_argument("--min-new-hybrids", type=int, default=100,
                        help="Score a year only if it has at least this many new hybrids.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    data_dir, out = Path(args.data_dir), Path(args.output_dir)
    rows, names, M, env_x = load_history(data_dir)
    D = 4 * M * (1 - M)
    print(f"[INFO] {len(rows):,} rows, {len(names):,} hybrids, {M.shape[1]:,} markers, "
          f"{env_x.shape[1]} numeric env inputs", flush=True)

    first_year = rows.groupby("Hybrid")["year"].min()
    rows["first_year"] = rows["Hybrid"].map(first_year)
    shares = rows.assign(new=rows["first_year"] == rows["year"]).groupby("year")["new"].mean()
    new_hybrids = rows[rows["first_year"] == rows["year"]].groupby("year")["Hybrid"].nunique()
    scored = [int(y) for y in new_hybrids.index if new_hybrids[y] >= args.min_new_hybrids and y > rows["year"].min()]
    years = {"new_panel": [y for y in scored if shares[y] >= RULE["new_panel_share"]],
             "extra": [y for y in scored if shares[y] < RULE["new_panel_share"]]}
    print(f"[INFO] new-panel years {years['new_panel']}; partial-panel years {years['extra']}", flush=True)

    per_env, folds = [], []
    for year in scored:
        train, held = rows[rows["year"] < year], rows[rows["year"] == year]
        new = ~held["Hybrid"].isin(set(train["Hybrid"])).to_numpy()
        preds = predict_panel(train, held, names, M, D, env_x)
        per_env.append(score_fold(year, held, preds, new))
        folds.append({"year": year, "new_panel": year in years["new_panel"], "n_train_rows": len(train),
                      "n_train_envs": train["Env"].nunique(), "n_heldout_rows": len(held),
                      "n_heldout_envs": held["Env"].nunique(), "new_hybrid_row_share": float(new.mean()),
                      "n_new_hybrids": int(held.loc[new, "Hybrid"].nunique())})
        print(f"[INFO] fold {year}: {len(preds)} models, {len(held):,} held-out rows", flush=True)
    per_env = pd.concat(per_env, ignore_index=True)

    reference_gap = check_reference(per_env, Path(args.reference_scores))
    if reference_gap > 1e-6:
        raise SystemExit(f"panel copies of the reference baselines differ from the record by {reference_gap:.3g}")

    results = {subset: analyze(per_env, years, subset, seed=args.seed) for subset in ("new", "all")}
    primary = results["new"]
    call = verdict(primary)

    out.mkdir(parents=True, exist_ok=True)
    per_env.to_csv(out / "per_env_pcc.csv.gz", index=False)
    pd.DataFrame(folds).to_csv(out / "folds.csv", index=False)
    for subset, result in results.items():
        result["scores"].rename_axis("model").to_csv(out / f"scores_{subset}.csv")
        result["year_agreement"].to_csv(out / f"year_agreement_{subset}.csv")
    summary = {
        "verdict": call, "rule": RULE, "env_pairs": ENV_PAIRS, "years": years,
        "reference_gap": reference_gap,
        "results": {subset: {k: v for k, v in result.items() if k not in ("scores", "year_agreement")}
                    for subset, result in results.items()},
    }
    write_json(out / "summary.json", summary)
    write_json(out / "manifest.json", {
        "created_utc": utc_now(), "git": git_state(), "invocation": invocation(),
        "inputs": {"X_train": file_record(data_dir / "X_train.csv", hash_contents=False),
                   "y_train": file_record(data_dir / "y_train.csv"),
                   "reference_scores": file_record(args.reference_scores)},
        "settings": {"seed": args.seed, "min_new_hybrids": args.min_new_hybrids},
    })

    pd.set_option("display.width", 200)
    print("\n" + primary["scores"].to_string(float_format="%.3f"))
    for year, t in primary["targets"].items():
        print(f"\n{year} (validation {t['validation_years']}): rho {t['rho']:.3f} "
              f"[{t['rho_boot_lo']:.3f}, {t['rho_boot_hi']:.3f}], ceiling {t['ceiling_rho']:.3f}, "
              f"env agree {t['env_agree']}/{len(ENV_PAIRS)}, chosen {t['chosen_by_validation']} "
              f"(rank {t['chosen_target_rank']}, regret {t['regret']:.3f})")
    print(f"\nenv contrasts: {primary['env_agree']}/{primary['env_cases']} agree "
          f"(same-year ceiling {primary['env_ceiling_agree']:.1f})")
    print(f"reference gap {reference_gap:.2g}; VERDICT {call}")
    print(f"[INFO] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
