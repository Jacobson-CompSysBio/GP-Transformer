#!/usr/bin/env python3
"""What makes a held-out set easy? One-feature and model-free references per set.

For the 2024 test and for every backtest fold's held-out rows, report:
  pcc_het, pcc_dosage  macro env-PCC of genome-wide heterozygosity / mean dosage. Nothing
                       is fitted; train_r_het shows the sign is also there in training.
  ridge                additive marker ridge fit on the set's training rows
  ridge_het            untuned within-env z-score average of ridge and heterozygosity
  transformer          saved predictions, and their within-env correlation with heterozygosity
  transformer_beyond_het  within-env partial correlation with yield, given heterozygosity
  pairwise_env_r       mean correlation between pairs of environments over shared hybrids:
                       how repeatable the set's hybrid ranking is, with no model at all

Uses 2024 yields. This is a diagnostic of the test set, not a model selector.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.cohort_ridge_baseline import N_ENV, ridge_predict  # noqa: E402
from utils.data_integrity import extract_hybrid_series  # noqa: E402

# Saved 2024 predictions; the two configs differ mainly in batch size and learning rate
TRANSFORMER_2024 = (
    "fulltf+strat+leo_moeenc8e2k256h_shared256h_lb0.01_envpcc_2048gbs_2.5e-05lr_1e-05wd_3000epochs_200es_1gxe_4heads_256emb_0.15do_submission.csv",
    "fulltf+strat+leo_moeenc8e2k256h_shared256h_lb0.01_envpcc_8192gbs_0.0001lr_1e-05wd_3000epochs_200es_1gxe_4heads_256emb_0.15do_submission.csv",
)


def macro_env_pcc(frame: pd.DataFrame, x: str, y: str = "y") -> float:
    per_env = frame.groupby("Env").apply(
        lambda g: g[y].corr(g[x]) if len(g) > 2 and g[x].nunique() > 1 else np.nan, include_groups=False
    )
    return float(per_env.mean())


def macro_partial_pcc(frame: pd.DataFrame, x: str, given: str, y: str = "y") -> float:
    def partial(g: pd.DataFrame) -> float:
        rxy, rxz, ryz = g[x].corr(g[y]), g[x].corr(g[given]), g[y].corr(g[given])
        denominator = np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
        return (rxy - rxz * ryz) / denominator if denominator > 0 else np.nan
    return float(frame.groupby("Env").apply(partial, include_groups=False).mean())


def zscore_within_env(frame: pd.DataFrame, column: str) -> pd.Series:
    grouped = frame.groupby("Env")[column]
    return (frame[column] - grouped.transform("mean")) / grouped.transform("std").replace(0.0, np.nan)


def pairwise_env_r(frame: pd.DataFrame, min_shared: int = 20) -> float:
    wide = frame.pivot_table(index="Hybrid", columns="Env", values="y", aggfunc="mean")
    corr = wide.corr(min_periods=min_shared).to_numpy()
    return float(np.nanmean(corr[np.triu_indices_from(corr, k=1)]))


def read_features(path: Path, marker_cols: list[str], chunksize: int = 5000):
    """Per-row heterozygosity and mean dosage, plus one marker row per hybrid."""
    rows, genotypes = [], {}
    for chunk in pd.read_csv(path, usecols=["id", "Env", *marker_cols], chunksize=chunksize):
        markers = chunk[marker_cols].to_numpy(dtype=np.float32)
        if markers.max() > 1.0 or markers.min() < 0.0:
            raise ValueError(f"{path}: expected marker values in [0, 1]")
        hybrid = extract_hybrid_series(chunk["id"], chunk["Env"], source=str(path))
        rows.append(pd.DataFrame({
            "Env": chunk["Env"].to_numpy(), "Hybrid": hybrid.to_numpy(),
            "het": (4 * markers * (1 - markers)).mean(axis=1), "dosage": markers.mean(axis=1),
        }))
        for name, row in zip(hybrid.to_numpy(), markers):
            genotypes.setdefault(name, row)
    return pd.concat(rows, ignore_index=True), genotypes


def describe_set(name: str, train: pd.DataFrame, test: pd.DataFrame, transformer: dict) -> dict:
    test = test.assign(ridge_het=zscore_within_env(test, "ridge") + zscore_within_env(test, "het"))
    return {
        "set": name,
        "rows": len(test), "envs": test["Env"].nunique(), "hybrids": test["Hybrid"].nunique(),
        "rows_per_env_hybrid": float(test.groupby(["Env", "Hybrid"]).size().mean()),
        "yield_sd": float(test.groupby("Env")["y"].std().mean()),
        "het_sd": float(test.groupby("Env")["het"].std().mean()),
        "train_r_het": macro_env_pcc(train, "het"),
        "pcc_het": macro_env_pcc(test, "het"),
        "pcc_dosage": macro_env_pcc(test, "dosage"),
        "ridge": macro_env_pcc(test, "ridge"),
        "ridge_het": macro_env_pcc(test, "ridge_het"),
        "transformer": transformer.get("pcc", np.nan),
        "transformer_r_het": transformer.get("r_het", np.nan),
        "transformer_beyond_het": transformer.get("beyond_het", np.nan),
        "pairwise_env_r": pairwise_env_r(test),
    }


def score_predictions(frame: pd.DataFrame) -> dict:
    return {"pcc": macro_env_pcc(frame, "Pred"), "r_het": macro_env_pcc(frame, "Pred", y="het"),
            "beyond_het": macro_partial_pcc(frame, "Pred", "het")}


def transformer_on_fold(glob: str, checkpoints_root: Path, het: np.ndarray) -> dict:
    """Seed-mean scores of a fold's saved outer predictions, at the LEO-selected checkpoint."""
    runs = []
    for path in sorted(checkpoints_root.glob(f"{glob}/backtest/outer_oof_predictions_leo.csv")):
        run = pd.read_csv(path, usecols=["row_index", "Env", "Actual", "Pred"])
        run = run.assign(y=run["Actual"], het=het[run["row_index"].to_numpy()])
        runs.append(score_predictions(run))
    return pd.DataFrame(runs).mean().to_dict() if runs else {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/maize_data_2014-2023_vs_2024_v2")
    parser.add_argument("--results-dir", default="data/results")
    parser.add_argument("--checkpoints-root", default="checkpoints")
    parser.add_argument("--output-dir", default="data/results/test_structure")
    args = parser.parse_args(argv)

    data, results, checkpoints = Path(args.data_dir), Path(args.results_dir), Path(args.checkpoints_root)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    marker_cols = pd.read_csv(data / "X_train.csv", nrows=0).columns.tolist()[2:-N_ENV]
    train, train_g = read_features(data / "X_train.csv", marker_cols)
    test, test_g = read_features(data / "X_test.csv", marker_cols)
    train["y"] = pd.read_csv(data / "y_train.csv")["Yield_Mg_ha"].to_numpy()
    test["y"] = pd.read_csv(data / "y_test.csv")["Yield_Mg_ha"].to_numpy()
    train["Year"] = train["Env"].str.extract(r"(\d{4})$")[0].astype(int)
    print(f"read {len(train):,} train and {len(test):,} test rows, {len(marker_cols):,} markers")

    shared = sorted(set(train_g) & set(test_g))
    differs = max((float(np.abs(train_g[h] - test_g[h]).max()) for h in shared), default=0.0)
    print(f"{len(shared)} hybrids in both files; largest marker difference between files {differs:.3f}")

    # additive ridge on 2024, the same recipe as scripts/cohort_ridge_baseline.py
    names = pd.Index(sorted(set(train_g) | set(test_g)))
    G = np.stack([train_g.get(h, test_g.get(h)) for h in names]).astype(np.float64)
    G -= G[names.get_indexer(sorted(train_g))].mean(axis=0)
    centered = train.assign(yc=train["y"] - train.groupby("Env")["y"].transform("mean"))
    means = centered.groupby("Hybrid")["yc"].mean()
    test_hybrids = test["Hybrid"].unique()
    pred = ridge_predict(G, names, means.index, means.to_numpy(), test_hybrids, 1.0)
    test["ridge"] = test["Hybrid"].map(pd.Series(pred, index=test_hybrids))

    new_mask = ~test["Hybrid"].isin(set(train["Hybrid"]))
    rows = []
    for filename in TRANSFORMER_2024:
        saved = pd.read_csv(results / filename).drop_duplicates(["Env", "Hybrid"])
        joined = test.merge(saved[["Env", "Hybrid", "Yield_Mg_ha"]].rename(columns={"Yield_Mg_ha": "Pred"}),
                            on=["Env", "Hybrid"], validate="one_to_one")
        batch = filename.split("envpcc_")[1].split("gbs")[0]
        rows.append(describe_set(f"2024 all, {batch} batch", train, test, score_predictions(joined)))
        new_rows = joined[joined["Hybrid"].isin(set(test.loc[new_mask, "Hybrid"]))]
        rows.append(describe_set(f"2024 new, {batch} batch", train, new_rows, score_predictions(new_rows)))
    for scheme, recipe in (("cohort_cv00", "*bt-{fold}+innerhyb0.15+*8192gbs*3000epochs*"),
                           ("known_tester_cv00", "*bt-{fold}+innerhyb0.15+*400epochs_400es*")):
        assignments = pd.read_csv(results / scheme / "v1" / "assignments.csv.gz")
        ridge = pd.read_csv(results / scheme / "v1" / "ridge_oof.csv.gz")
        for fold, group in assignments.groupby("fold_id", sort=False):
            fold_train = train.iloc[group.loc[group["role"] == "train", "row_index"].to_numpy()]
            fold_test = train.iloc[group.loc[group["role"] == "validation", "row_index"].to_numpy()].copy()
            oof = ridge[ridge["fold_id"] == fold].set_index("row_index")["Pred"]
            fold_test["ridge"] = oof.reindex(fold_test.index).to_numpy()
            model = transformer_on_fold(recipe.format(fold=fold), checkpoints, train["het"].to_numpy())
            rows.append(describe_set(fold, fold_train, fold_test, model))
            print(f"done {fold}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(out / "test_structure.csv", index=False)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    print("\n" + table.to_string(index=False, float_format="%.3f"))

    per_year = pd.DataFrame([
        {"year": year, "rows": len(frame), "envs": frame["Env"].nunique(), "hybrids": frame["Hybrid"].nunique(),
         "het_mean": frame["het"].mean(), "het_sd": frame.groupby("Env")["het"].std().mean(),
         "pcc_het": macro_env_pcc(frame, "het"), "pcc_dosage": macro_env_pcc(frame, "dosage"),
         "pairwise_env_r": pairwise_env_r(frame)}
        for year, frame in [*train.groupby("Year"), (2024, test)]
    ])
    per_year.to_csv(out / "per_year.csv", index=False)
    print("\nall rows of each year:\n" + per_year.to_string(index=False, float_format="%.3f"))
    relation = table[table["set"].str.contains("cohort|year|2024 new, 2048")]
    print("\nacross held-out sets (folds overlap, so descriptive only):")
    print(relation[["pcc_het", "het_sd", "ridge", "transformer"]].corr(method="spearman").to_string(float_format="%.2f"))
    print("\nacross years, het_sd vs pcc_het Spearman: %.2f" % per_year["het_sd"].corr(per_year["pcc_het"], method="spearman"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
